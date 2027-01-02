// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Namespace-claim integration: the Lease acquire/renew/release branches
//! against the fake apiserver with a simulated clock — the 404 re-acquire,
//! the 409 release-not-overwrite, and the fail-closed rejection table of
//! the Python AIPerf operator's `namespace_claim`.

use std::rc::Rc;

use aiperf_kube::operator::engine::namespace_claim::{
    ClaimError, NamespaceClaim, NamespaceOwnershipStatus, validate_startup_scope,
};
use serde_json::json;

use crate::operator_engine_integration::fake_apiserver::FakeApiserver;
use crate::operator_engine_integration::sim::{self, sim_clock};

fn lease_body(holder: &str, renew_time: &str, seconds: i64) -> serde_json::Value {
    json!({
        "metadata": {"name": "aiperf-operator", "namespace": "ns", "resourceVersion": "7"},
        "spec": {
            "holderIdentity": holder,
            "leaseDurationSeconds": seconds,
            "acquireTime": renew_time,
            "renewTime": renew_time,
            "leaseTransitions": 0,
        },
    })
}

fn fixture(
    identity: &str,
) -> (
    Rc<FakeApiserver>,
    Rc<NamespaceClaim>,
    Rc<aiperf_core::clock::SimClock>,
) {
    let fake = FakeApiserver::new("aiperfjobs");
    fake.namespaces.borrow_mut().push("ns".to_owned());
    let (sim, clock) = sim_clock();
    let claim = Rc::new(NamespaceClaim::new(
        identity.to_owned(),
        300,
        fake.clone(),
        clock,
    ));
    (fake, claim, sim)
}

#[test]
fn readiness_fails_on_claim_loss_stalled_renewal_and_stop() {
    sim::run_local(async {
        let (fake, claim, sim) = fixture("op-1");
        assert!(!claim.is_ready());
        claim.start(&["ns".to_owned()]).await.unwrap();
        assert!(claim.is_ready());
        // No executor turn for the renewal task: health must reject stale
        // proof even if its task remains alive but has made no progress.
        sim.advance_to(300_000_000_000);
        assert!(!claim.is_ready());
        claim.renew().await;
        assert!(claim.is_ready());
        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("rival", "2026-10-26T00:05:00.000000Z", 300),
        );
        claim.renew().await;
        assert!(
            !claim.is_ready(),
            "a live renewal task is insufficient without the configured claim"
        );
        claim.stop().await;
        assert!(!claim.is_ready());

        let (fake, global, _sim) = fixture("");
        global.start(&[]).await.unwrap();
        assert!(global.is_ready());
        fake.lease_list_failures.borrow_mut().push_back(403);
        global.renew().await;
        assert!(
            !global.is_ready(),
            "a failed global claim inventory revokes readiness"
        );
        global.renew().await;
        assert!(global.is_ready());
        global.stop().await;
        assert!(!global.is_ready());
    });
}

async fn resolve_listed_global_miss(
    fake: &FakeApiserver,
    claim: &Rc<NamespaceClaim>,
    namespace: &str,
) {
    assert_eq!(
        claim.ownership_status(namespace),
        NamespaceOwnershipStatus::Owned,
        "the completed uncontended LIST supplies the cache-miss fallback"
    );
    assert!(
        fake.lease_read_calls.borrow().is_empty(),
        "the fallback is available before the background GET executes"
    );
    sim::settle().await;
    assert_eq!(fake.lease_read_calls.borrow().as_slice(), &[namespace]);
    assert_eq!(
        claim.ownership_status(namespace),
        NamespaceOwnershipStatus::Owned,
        "the completed Lease 404 confirms the LIST fallback"
    );
}

#[test]
fn acquire_writes_the_lease_for_a_free_namespace() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        claim.acquire("ns").await.expect("acquired");
        let lease = fake.leases.borrow().get("ns").cloned().expect("lease");
        assert_eq!(lease["spec"]["holderIdentity"], json!("op-1"));
        assert_eq!(lease["spec"]["leaseDurationSeconds"], json!(300));
        assert_eq!(lease["spec"]["leaseTransitions"], json!(0));
        // The Lease renewTime uses the microsecond Z format.
        assert!(
            lease["spec"]["renewTime"]
                .as_str()
                .expect("renewTime")
                .ends_with('Z')
        );
        assert!(claim.owns("ns"));
        assert_eq!(claim.holder_of("ns"), Some("op-1".to_owned()));
    });
}

#[test]
fn acquire_raises_a_conflict_for_a_live_rival() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("op-2", "2026-10-26T00:00:00.000000Z", 300),
        );
        let error = claim.acquire("ns").await.expect_err("conflict");
        let ClaimError::Conflict(conflict) = error else {
            panic!("expected a conflict");
        };
        assert_eq!(conflict.namespace, "ns");
        assert_eq!(conflict.holder, "op-2");
        assert!(
            conflict
                .to_string()
                .contains("namespace 'ns' is claimed by operator 'op-2'; uninstall that operator")
        );
        // The conflict is recorded: the scoped operator does not own it.
        assert!(!claim.owns("ns"));
        assert_eq!(claim.holder_of("ns"), Some("op-2".to_owned()));
    });
}

#[test]
fn acquire_takes_over_an_expired_rival_with_a_conditional_replace() {
    sim::run_local(async {
        let (fake, claim, sim) = fixture("op-1");
        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("op-2", "2026-10-25T00:00:00.000000Z", 300),
        );
        let _ = sim;
        claim.acquire("ns").await.expect("takeover");
        let lease = fake.leases.borrow().get("ns").cloned().expect("lease");
        assert_eq!(lease["spec"]["holderIdentity"], json!("op-1"));
        assert_eq!(lease["spec"]["leaseTransitions"], json!(1));
        assert!(claim.owns("ns"));
    });
}

#[test]
fn acquire_is_idempotent_for_the_same_identity() {
    sim::run_local(async {
        let (_fake, claim, _sim) = fixture("op-1");
        claim.acquire("ns").await.expect("first");
        claim.acquire("ns").await.expect("second");
        assert!(claim.owns("ns"));
    });
}

#[test]
fn acquire_waits_out_a_namespace_that_does_not_exist_yet() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        fake.namespaces.borrow_mut().clear();
        claim.acquire("ns").await.expect("pending, not failed");
        assert!(!claim.owns("ns"), "pending is not owned");
        // The namespace appears; the renewal re-acquires it.
        fake.namespaces.borrow_mut().push("ns".to_owned());
        claim.renew().await;
        assert!(claim.owns("ns"));
    });
}

#[test]
fn renew_refreshes_owned_leases_with_the_resource_version_precondition() {
    sim::run_local(async {
        let (fake, claim, sim) = fixture("op-1");
        claim.acquire("ns").await.expect("acquired");
        sim.advance_to(100_000_000_000);
        claim.renew().await;
        let lease = fake.leases.borrow().get("ns").cloned().expect("lease");
        // The renewal is the merge-patch carrying the observed RV and the
        // advanced renewTime.
        assert_eq!(lease["spec"]["holderIdentity"], json!("op-1"));
        let renew = lease["spec"]["renewTime"]
            .as_str()
            .expect("renewTime")
            .to_owned();
        assert_eq!(renew, "2026-10-26T00:01:40.000000Z");
        // The fake enforced the precondition (it 409s on a mismatch), so a
        // successful renewal proves the observed RV was carried.
        assert!(claim.owns("ns"));
    });
}

#[test]
fn renew_recreates_a_deleted_lease() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        claim.acquire("ns").await.expect("acquired");
        fake.leases.borrow_mut().remove("ns");
        claim.renew().await;
        let lease = fake.leases.borrow().get("ns").cloned().expect("recreated");
        assert_eq!(lease["spec"]["holderIdentity"], json!("op-1"));
        assert!(claim.owns("ns"));
    });
}

#[test]
fn renew_releases_a_namespace_a_rival_won_in_the_race() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        claim.acquire("ns").await.expect("acquired");
        // A rival acquires in the read-then-write window: the conditional
        // patch's resourceVersion precondition fails with 409, and the
        // namespace must be RELEASED, never overwritten.
        fake.lease_patch_failures.borrow_mut().push_back(409);
        claim.renew().await;
        assert!(!claim.owns("ns"), "the rival's win is honored");
        assert_eq!(
            fake.leases.borrow()["ns"]["spec"]["holderIdentity"],
            json!("op-1"),
            "a conflicting renewal never overwrites the stored lease"
        );
    });
}

#[test]
fn renew_releases_on_a_live_rival_seen_in_the_read() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        claim.acquire("ns").await.expect("acquired");
        // The read itself shows a live rival (its RV still matches): release
        // without ever issuing a patch.
        let mut rival = lease_body("op-2", "2026-10-26T00:00:00.000000Z", 300);
        rival["metadata"]["resourceVersion"] =
            fake.leases.borrow()["ns"]["metadata"]["resourceVersion"].clone();
        let patches_before = fake.patch_calls.borrow().len();
        fake.leases.borrow_mut().insert("ns".to_owned(), rival);
        claim.renew().await;
        assert!(!claim.owns("ns"));
        assert_eq!(
            fake.patch_calls.borrow().len(),
            patches_before,
            "no write races a live rival"
        );
    });
}

#[test]
fn renew_reacquires_when_the_rivals_lease_expired() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        claim.acquire("ns").await.expect("acquired");
        // A rival took over, but its own lease has long expired.
        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("op-2", "2026-10-25T00:00:00.000000Z", 300),
        );
        claim.renew().await;
        assert!(claim.owns("ns"), "expired rival → re-acquired");
        assert_eq!(
            fake.leases.borrow()["ns"]["spec"]["holderIdentity"],
            json!("op-1")
        );
    });
}

#[test]
fn renew_fails_closed_on_any_other_rejection() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        claim.acquire("ns").await.expect("acquired");
        // RBAC revoked: the renewal patch is rejected with 403, and the
        // conflict-checked re-acquisition is rejected too.
        fake.lease_patch_failures.borrow_mut().push_back(403);
        fake.lease_create_failures.borrow_mut().push_back(403);
        claim.renew().await;
        assert!(
            !claim.owns("ns"),
            "an unproven claim fails closed immediately"
        );
        assert_eq!(claim.holder_of("ns"), None);
        // The rejection healed: the next renewal re-acquires through the
        // conflict-checked path and restores ownership.
        claim.renew().await;
        assert!(claim.owns("ns"));
    });
}

#[test]
fn renew_fails_closed_when_lease_read_fails() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        claim.acquire("ns").await.expect("acquired");
        // The read failure makes ownership unproven. Keep re-acquisition
        // failing too so the cached ownership at the public boundary is
        // observable before a later successful renewal heals it.
        fake.lease_read_failures.borrow_mut().push_back(500);
        fake.lease_create_failures.borrow_mut().push_back(500);
        claim.renew().await;
        assert!(
            !claim.owns("ns"),
            "an unreadable claim fails closed immediately"
        );
        assert_eq!(claim.holder_of("ns"), None);
        assert!(
            fake.lease_create_failures.borrow().is_empty(),
            "the read failure requests conflict-checked re-acquisition"
        );
        claim.renew().await;
        assert!(claim.owns("ns"), "fresh renewal proof restores ownership");
    });
}

#[test]
fn renew_fails_closed_when_deleted_lease_reacquisition_fails() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        claim.acquire("ns").await.expect("acquired");
        fake.leases.borrow_mut().remove("ns");
        fake.lease_create_failures.borrow_mut().push_back(500);
        claim.renew().await;
        assert!(
            !claim.owns("ns"),
            "a deleted lease releases ownership before re-acquisition"
        );
        assert_eq!(claim.holder_of("ns"), None);
        assert!(
            fake.lease_create_failures.borrow().is_empty(),
            "the deleted lease requests conflict-checked re-acquisition"
        );
    });
}

#[test]
fn renew_fails_closed_when_expired_rival_reacquisition_fails() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        claim.acquire("ns").await.expect("acquired");
        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("op-2", "2026-10-25T00:00:00.000000Z", 300),
        );
        fake.lease_create_failures.borrow_mut().push_back(500);
        claim.renew().await;
        assert!(
            !claim.owns("ns"),
            "an expired rival releases ownership before re-acquisition"
        );
        assert_eq!(claim.holder_of("ns"), None);
        assert!(
            fake.lease_create_failures.borrow().is_empty(),
            "the expired rival requests conflict-checked re-acquisition"
        );
    });
}

#[test]
fn renew_fails_closed_when_patch_404_reacquisition_fails() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        claim.acquire("ns").await.expect("acquired");
        fake.lease_patch_failures.borrow_mut().push_back(404);
        fake.lease_create_failures.borrow_mut().push_back(500);
        claim.renew().await;
        assert!(
            !claim.owns("ns"),
            "a vanished patched lease releases ownership before re-acquisition"
        );
        assert_eq!(claim.holder_of("ns"), None);
        assert!(
            fake.lease_create_failures.borrow().is_empty(),
            "the patch 404 requests conflict-checked re-acquisition"
        );
    });
}

#[test]
fn holder_treats_403_as_an_rbac_denial_and_404_as_unclaimed() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        // 403 is an RBAC denial, not evidence of absence: it propagates so
        // the caller fails closed instead of treating an unreadable claim as
        // a free namespace.
        fake.lease_read_failures.borrow_mut().push_back(403);
        assert!(claim.holder("ns").await.is_err(), "403 propagates");
        // A 404 is a genuine absence: unclaimed, recorded as such.
        fake.lease_read_failures.borrow_mut().push_back(404);
        assert_eq!(claim.holder("ns").await.expect("404 maps to none"), None);
        fake.lease_read_failures.borrow_mut().push_back(500);
        assert!(claim.holder("ns").await.is_err(), "other errors propagate");
    });
}

#[test]
fn the_global_operator_writes_nothing_and_defers_to_scoped_operators() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("");
        // Global with a live scoped claim elsewhere.
        fake.leases.borrow_mut().insert(
            "other".to_owned(),
            lease_body("op-2", "2026-10-26T00:00:00.000000Z", 300),
        );
        claim.start(&[]).await.expect("start");
        resolve_listed_global_miss(&fake, &claim, "ns").await;
        assert!(
            claim.owns("ns"),
            "global owns resolved unclaimed namespaces"
        );
        assert!(!claim.owns("other"), "global defers to the scoped holder");
        assert!(
            fake.patch_calls.borrow().is_empty(),
            "global writes nothing"
        );
        claim.stop().await;
    });
}

#[test]
fn a_global_cache_missing_namespace_uses_the_list_fallback_while_refreshing() {
    sim::run_local(async {
        use aiperf_kube::operator::engine::registry::FilterContext;
        let (fake, claim, _sim) = fixture("");
        claim.refresh_all().await;
        let body = json!({"metadata":{"namespace":"late-namespace"}});
        let gate = claim.owns_namespace_filter();
        assert!(
            !gate(&FilterContext {
                body: &json!({"metadata":{}})
            }),
            "a body missing namespace metadata is never globally owned"
        );
        assert_eq!(claim.refresh_task_count(), 0);
        assert_eq!(
            claim.ownership_status("late-namespace"),
            NamespaceOwnershipStatus::Owned
        );
        assert!(
            gate(&FilterContext { body: &body }),
            "a completed uncontended LIST supplies authority while GET is pending"
        );
        assert_eq!(
            claim.refresh_task_count(),
            1,
            "concurrent misses share one point read"
        );
        assert!(fake.lease_read_calls.borrow().is_empty());
        sim::settle().await;
        assert_eq!(
            fake.lease_read_calls.borrow().as_slice(),
            &["late-namespace"]
        );
        assert_eq!(
            claim.ownership_status("late-namespace"),
            NamespaceOwnershipStatus::Owned
        );
        assert!(
            gate(&FilterContext { body: &body }),
            "a completed Lease 404 confirms the LIST fallback"
        );
        claim.stop().await;
    });
}

#[test]
fn a_scoped_claim_created_after_the_global_list_revokes_the_cache_miss_fallback() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("");
        claim.refresh_all().await;
        fake.leases.borrow_mut().insert(
            "late-namespace".to_owned(),
            lease_body("rival", "2026-10-26T00:00:00.000000Z", 300),
        );
        assert_eq!(
            claim.ownership_status("late-namespace"),
            NamespaceOwnershipStatus::Owned,
            "the LIST fallback has periodic-cache lag until the rival is observed"
        );
        assert!(fake.lease_read_calls.borrow().is_empty());
        sim::settle().await;
        assert_eq!(
            fake.lease_read_calls.borrow().as_slice(),
            &["late-namespace"]
        );
        assert_eq!(
            claim.ownership_status("late-namespace"),
            NamespaceOwnershipStatus::NotOwned
        );
        assert!(
            !claim.owns("late-namespace"),
            "observing the live rival revokes the fallback"
        );
        assert_eq!(claim.holder_of("late-namespace").as_deref(), Some("rival"));
        assert!(fake.patch_calls.borrow().is_empty());
        claim.stop().await;
    });
}

#[test]
fn failed_global_cache_miss_refresh_remains_unresolved_until_revalidated() {
    sim::run_local(async {
        for status in [403, 500] {
            let (fake, claim, clock) = fixture("");
            claim.refresh_all().await;
            fake.lease_read_failures.borrow_mut().push_back(status);
            assert_eq!(
                claim.ownership_status("late-namespace"),
                NamespaceOwnershipStatus::Owned,
                "the successful LIST supplies fallback before GET reports failure"
            );
            sim::settle().await;
            assert!(
                fake.lease_read_failures.borrow().is_empty(),
                "the failed read actually ran"
            );
            assert_eq!(
                claim.ownership_status("late-namespace"),
                NamespaceOwnershipStatus::Unresolved,
                "failed refresh{status} is not lease absence"
            );
            for _ in 0..8 {
                assert!(!claim.owns("late-namespace"));
                sim::settle().await;
            }
            assert_eq!(fake.lease_read_calls.borrow().len(), 1);
            clock.advance_to(99_999_999_999);
            assert!(!claim.owns("late-namespace"));
            sim::settle().await;
            assert_eq!(
                fake.lease_read_calls.borrow().len(),
                1,
                "failed GETs back off at renewal cadence"
            );
            clock.advance_to(100_000_000_000);
            assert_eq!(
                claim.ownership_status("late-namespace"),
                NamespaceOwnershipStatus::Unresolved,
                "scheduling the due retry does not restore authority"
            );
            sim::settle().await;
            assert_eq!(fake.lease_read_calls.borrow().len(), 2);
            assert_eq!(
                claim.ownership_status("late-namespace"),
                NamespaceOwnershipStatus::Owned,
                "a later actual 404 can validate unclaimed authority"
            );
            claim.stop().await;
        }
    });
}

#[test]
fn global_relist_includes_deleted_and_expired_cached_claims() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("");
        for ns in ["deleted", "expired", "remaining"] {
            fake.leases.borrow_mut().insert(
                ns.to_owned(),
                lease_body("rival", "2026-10-26T00:00:00.000000Z", 300),
            );
        }
        claim.refresh_all().await;
        for ns in ["deleted", "expired", "remaining"] {
            assert_eq!(
                claim.ownership_status(ns),
                NamespaceOwnershipStatus::NotOwned
            );
            assert_eq!(claim.holder_of(ns).as_deref(), Some("rival"));
        }
        fake.leases.borrow_mut().remove("deleted");
        fake.leases.borrow_mut().insert(
            "expired".to_owned(),
            lease_body("rival", "2026-10-25T00:00:00.000000Z", 300),
        );
        claim.refresh_all().await;
        for ns in ["deleted", "expired"] {
            assert_eq!(
                claim.ownership_status(ns),
                NamespaceOwnershipStatus::Owned,
                "a completed relist must revoke the stale rival for {ns}"
            );
            assert_eq!(claim.holder_of(ns), None);
        }
        assert_eq!(
            claim.ownership_status("remaining"),
            NamespaceOwnershipStatus::NotOwned
        );
        assert_eq!(claim.holder_of("remaining").as_deref(), Some("rival"));
        assert_eq!(
            fake.leases.borrow().len(),
            2,
            "the global operator writes no claims"
        );
        claim.stop().await;
    });
}

#[test]
fn a_global_operator_fails_closed_on_a_cache_miss_before_its_first_list() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("");
        // A scoped claim exists on "ns", but the global operator has not yet
        // completed a cluster-wide list: on a cache miss it cannot distinguish
        // an unclaimed namespace from one whose live claim it has not seen, so
        // it fails closed instead of assuming ownership.
        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("op-2", "2026-10-26T00:00:00.000000Z", 300),
        );
        assert!(
            !claim.owns("ns"),
            "no ownership is assumed before the first authoritative list"
        );
        assert_eq!(
            claim.refresh_task_count(),
            1,
            "the unresolved miss schedules one holder resolution"
        );
        assert!(!claim.owns("ns"));
        assert_eq!(
            claim.refresh_task_count(),
            1,
            "repeated pre-list misses reuse the pending resolution"
        );
        // The miss schedules a background holder resolution, which reads the
        // Lease directly and records the scoped holder: the deferral is
        // durable, not a transient miss.
        sim::settle().await;
        assert!(
            !claim.owns("ns"),
            "the scoped claim is honored after resolution"
        );
        assert_eq!(claim.holder_of("ns"), Some("op-2".to_owned()));
        // The global operator never writes a Lease, even while resolving.
        assert!(fake.patch_calls.borrow().is_empty());
    });
}

#[test]
fn namespace_authority_recovery_delay_tracks_claim_recovery_paths() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("");
        let retry = claim.namespace_authority_retry();
        let body = json!({"metadata": {"namespace": "ns"}});
        let context = aiperf_kube::operator::engine::registry::FilterContext { body: &body };
        assert_eq!(retry(&context), Some(claim.renew_interval()));
        claim.stop().await;

        claim.refresh_all().await;
        assert_eq!(
            claim.ownership_status("ns"),
            NamespaceOwnershipStatus::Owned
        );
        assert_eq!(retry(&context), None);
        claim.stop().await;

        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("op-2", "2026-10-26T00:00:00.000000Z", 300),
        );
        claim.refresh_all().await;
        assert_eq!(
            claim.ownership_status("ns"),
            NamespaceOwnershipStatus::NotOwned
        );
        assert_eq!(
            retry(&context),
            Some(claim.renew_interval()),
            "a global rival can lapse and restore this operator's authority"
        );
        claim.stop().await;

        let (fake, scoped, _sim) = fixture("op-1");
        let scoped_retry = scoped.namespace_authority_retry();
        assert_eq!(
            scoped.ownership_status("ns"),
            NamespaceOwnershipStatus::Unresolved
        );
        assert_eq!(
            scoped_retry(&context),
            None,
            "an unresolved namespace outside the scoped claim also stays asleep"
        );
        scoped.stop().await;
        scoped.holder("ns").await.expect("confirmed absence");
        assert_eq!(
            scoped.ownership_status("ns"),
            NamespaceOwnershipStatus::NotOwned
        );
        assert_eq!(
            scoped_retry(&context),
            None,
            "a namespace outside the scoped claim stays asleep"
        );

        scoped.acquire("ns").await.expect("scoped acquisition");
        assert_eq!(scoped_retry(&context), None);
        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("op-2", "2026-10-26T00:00:00.000000Z", 300),
        );
        scoped.renew().await;
        assert_eq!(
            scoped.ownership_status("ns"),
            NamespaceOwnershipStatus::NotOwned
        );
        assert_eq!(
            scoped_retry(&context),
            None,
            "a live rival releases the scoped claim and ends its recovery wake"
        );
        scoped.stop().await;

        let (pending_fake, pending, _sim) = fixture("op-1");
        let pending_retry = pending.namespace_authority_retry();
        pending_fake.namespaces.borrow_mut().clear();
        pending.acquire("ns").await.expect("pending acquisition");
        pending_fake.namespaces.borrow_mut().push("ns".to_owned());
        pending_fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("op-2", "2026-10-26T00:00:00.000000Z", 300),
        );
        pending.renew().await;
        assert_eq!(
            pending.ownership_status("ns"),
            NamespaceOwnershipStatus::NotOwned
        );
        assert_eq!(
            pending_retry(&context),
            Some(pending.renew_interval()),
            "a pending scoped claim keeps its recovery wake while a rival is live"
        );
        pending.stop().await;
    });
}

async fn stale_point_read_does_not_overwrite_a_newer_list(initial_holder: Option<&str>) {
    let (fake, claim, _sim) = fixture("");
    let (open, gate) = tokio::sync::oneshot::channel();
    *fake.lease_read_gate.borrow_mut() = Some(gate);
    if let Some(holder) = initial_holder {
        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body(holder, "2026-10-26T00:00:00.000000Z", 300),
        );
    }

    assert!(!claim.owns("ns"), "the pre-list miss fails closed");
    // Let the background read capture its snapshot and park on the gate.
    tokio::task::yield_now().await;
    fake.leases.borrow_mut().insert(
        "ns".to_owned(),
        lease_body("op-2", "2026-10-26T00:00:00.000000Z", 300),
    );
    claim.refresh_all().await;
    assert!(!claim.owns("ns"));
    assert_eq!(claim.holder_of("ns"), Some("op-2".to_owned()));

    open.send(()).expect("the point read is pending");
    sim::settle().await;
    assert!(
        !claim.owns("ns"),
        "stale point-read absence cannot restore global ownership"
    );
    assert_eq!(
        claim.holder_of("ns"),
        Some("op-2".to_owned()),
        "stale point-read evidence cannot replace the newer list"
    );
    assert!(fake.patch_calls.borrow().is_empty());
}

#[test]
fn a_delayed_absence_cannot_overwrite_a_newer_authoritative_list() {
    sim::run_local(stale_point_read_does_not_overwrite_a_newer_list(None));
}

#[test]
fn a_delayed_stale_holder_cannot_overwrite_a_newer_authoritative_list() {
    sim::run_local(stale_point_read_does_not_overwrite_a_newer_list(Some(
        "op-1",
    )));
}

#[test]
fn a_point_read_started_during_a_list_cannot_overwrite_its_newer_result() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("");
        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("op-2", "2026-10-26T00:00:00.000000Z", 300),
        );
        let (list_open, list_gate) = tokio::sync::oneshot::channel();
        let (read_open, read_gate) = tokio::sync::oneshot::channel();
        *fake.lease_read_gate.borrow_mut() = Some(read_gate);
        *fake.lease_list_gate.borrow_mut() = Some(list_gate);
        let listing = tokio::task::spawn_local({
            let claim = claim.clone();
            async move { claim.refresh_all().await }
        });
        // The LIST snapshots the live claim before its response is held. The
        // overlapping point read then observes absence before either response
        // is released.
        sim::settle().await;
        fake.leases.borrow_mut().remove("ns");
        assert!(!claim.owns("ns"));
        sim::settle().await;

        list_open.send(()).expect("the list is pending");
        listing.await.expect("the list task completes");
        assert!(!claim.owns("ns"));
        assert_eq!(claim.holder_of("ns"), Some("op-2".to_owned()));

        read_open.send(()).expect("the point read is pending");
        sim::settle().await;
        assert!(
            !claim.owns("ns"),
            "an overlapping absence cannot restore global ownership"
        );
        assert_eq!(claim.holder_of("ns"), Some("op-2".to_owned()));
        assert!(fake.patch_calls.borrow().is_empty());
    });
}

#[test]
fn a_delayed_point_read_cannot_overwrite_a_newer_list_snapshot() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("");
        // The point read of an unlisted miss observes no Lease, but its response
        // is delayed past the next cluster-wide list.
        let (open, gate) = tokio::sync::oneshot::channel();
        *fake.lease_read_gate.borrow_mut() = Some(gate);
        assert!(!claim.owns("ns"), "unlisted: fail closed");
        sim::settle().await;
        // A scoped operator then claims the namespace and a list sees it.
        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("op-2", "2026-10-26T00:00:00.000000Z", 300),
        );
        claim.refresh_all().await;
        assert_eq!(claim.holder_of("ns"), Some("op-2".to_owned()));
        assert!(!claim.owns("ns"));
        // The stale 404 now arrives: it must not erase the newer proof.
        open.send(()).expect("the delayed read is still waiting");
        sim::settle().await;
        assert_eq!(
            claim.holder_of("ns"),
            Some("op-2".to_owned()),
            "an older point read must not replace the list's snapshot"
        );
        assert!(
            !claim.owns("ns"),
            "the global operator must not reconcile beside the live scoped owner"
        );
    });
}

fn set_rival(fake: &FakeApiserver, present: bool) {
    if present {
        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("op-2", "2026-10-26T00:00:00.000000Z", 300),
        );
    } else {
        fake.leases.borrow_mut().remove("ns");
    }
}

async fn overlapping_snapshots(
    list_starts_first: bool,
    list_finishes_first: bool,
    list_has_rival: bool,
) {
    let (fake, claim, _sim) = fixture("");
    fake.lease_list_failures.borrow_mut().push_back(500);
    claim.refresh_all().await;
    let (list_open, list_gate) = tokio::sync::oneshot::channel();
    let (point_open, point_gate) = tokio::sync::oneshot::channel();
    *fake.lease_list_gate.borrow_mut() = Some(list_gate);
    *fake.lease_read_gate.borrow_mut() = Some(point_gate);

    let listing;
    if list_starts_first {
        set_rival(&fake, list_has_rival);
        let claims = claim.clone();
        listing = tokio::task::spawn_local(async move { claims.refresh_all().await });
        sim::settle().await;
        assert!(
            fake.lease_list_gate.borrow().is_none(),
            "LIST took its snapshot"
        );
        set_rival(&fake, !list_has_rival);
        assert!(!claim.owns("ns"));
    } else {
        set_rival(&fake, !list_has_rival);
        assert!(!claim.owns("ns"));
        sim::settle().await;
        assert!(
            fake.lease_read_gate.borrow().is_none(),
            "GET took its snapshot"
        );
        set_rival(&fake, list_has_rival);
        let claims = claim.clone();
        listing = tokio::task::spawn_local(async move { claims.refresh_all().await });
    }
    sim::settle().await;
    assert!(fake.lease_list_gate.borrow().is_none());
    assert!(fake.lease_read_gate.borrow().is_none());
    assert_eq!(fake.lease_read_calls.borrow().as_slice(), &["ns"]);

    if list_finishes_first {
        list_open.send(()).expect("LIST is pending");
        listing.await.expect("LIST completed");
        assert!(
            !claim.owns("ns"),
            "LIST absence cannot grant authority while its overlapping GET is pending"
        );
        point_open.send(()).expect("GET is pending");
        sim::settle().await;
    } else {
        point_open.send(()).expect("GET is pending");
        sim::settle().await;
        list_open.send(()).expect("LIST is pending");
        listing.await.expect("LIST completed");
    }
    assert_eq!(claim.holder_of("ns"), Some("op-2".to_owned()));
    assert_eq!(
        claim.ownership_status("ns"),
        NamespaceOwnershipStatus::NotOwned
    );
    let filter = claim.owns_namespace_filter();
    assert!(!filter(
        &aiperf_kube::operator::engine::registry::FilterContext {
            body: &json!({"metadata": {"namespace": "ns"}}),
        }
    ));

    // A later, non-overlapping observation is fresh enough to release the
    // conservative deferral. Neither denial nor uncertainty is a permanent latch.
    set_rival(&fake, false);
    claim.renew().await;
    assert_eq!(claim.holder_of("ns"), None);
    assert!(
        claim.owns("ns"),
        "a fresh unclaimed LIST restores authority"
    );
    claim.stop().await;
}

#[test]
fn old_absent_list_finishing_last_keeps_the_new_point_holder() {
    sim::run_local(overlapping_snapshots(true, false, false));
}

#[test]
fn old_absent_list_finishing_first_cannot_discard_the_new_point_holder() {
    sim::run_local(overlapping_snapshots(true, true, false));
}

#[test]
fn old_live_list_finishing_last_is_not_erased_by_overlapping_point_absence() {
    sim::run_local(overlapping_snapshots(true, false, true));
}

#[test]
fn old_live_list_finishing_first_is_not_erased_by_overlapping_point_absence() {
    sim::run_local(overlapping_snapshots(true, true, true));
}

#[test]
fn old_live_point_finishing_last_is_not_discarded_by_overlapping_list_absence() {
    sim::run_local(overlapping_snapshots(false, true, false));
}

#[test]
fn old_live_point_finishing_first_is_not_erased_by_overlapping_list_absence() {
    sim::run_local(overlapping_snapshots(false, false, false));
}

#[test]
fn old_absent_point_finishing_last_cannot_erase_the_new_list_holder() {
    sim::run_local(overlapping_snapshots(false, true, true));
}

#[test]
fn old_absent_point_finishing_first_cannot_erase_the_new_list_holder() {
    sim::run_local(overlapping_snapshots(false, false, true));
}

#[test]
fn an_unlisted_namespace_is_resolved_once_not_per_check() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("");
        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("op-2", "2026-10-26T00:00:00.000000Z", 300),
        );
        assert!(!claim.owns("ns"));
        sim::settle().await;
        assert_eq!(claim.holder_of("ns"), Some("op-2".to_owned()));
        // The holder is recorded; later checks while the list stays unavailable
        // must not read the Lease again. A scripted failure would be consumed by
        // any repeat read.
        fake.lease_read_failures.borrow_mut().push_back(500);
        for _ in 0..3 {
            assert!(!claim.owns("ns"));
            sim::settle().await;
        }
        assert_eq!(
            fake.lease_read_failures.borrow().len(),
            1,
            "a resolved namespace is not re-read on every check"
        );
    });
}

async fn completed_overlapping_absence(initially_listed: bool) {
    let (fake, claim, _clock) = fixture("");
    if !initially_listed {
        fake.lease_list_failures.borrow_mut().push_back(500);
    }
    claim.refresh_all().await;
    let (open, gate) = tokio::sync::oneshot::channel();
    *fake.lease_list_gate.borrow_mut() = Some(gate);
    let claims = claim.clone();
    let listing = tokio::task::spawn_local(async move { claims.refresh_all().await });
    sim::settle().await;
    assert!(
        fake.lease_list_gate.borrow().is_none(),
        "LIST snapshotted absence"
    );
    assert_eq!(claim.owns("ns"), initially_listed);
    sim::settle().await;
    assert_eq!(fake.lease_read_calls.borrow().as_slice(), &["ns"]);
    // This failure must remain unconsumed: a successful overlapping 404 is a
    // completed resolution, although its ambiguous absence grants no authority.
    fake.lease_read_failures.borrow_mut().push_back(500);
    for _ in 0..8 {
        assert_eq!(
            claim.ownership_status("ns"),
            NamespaceOwnershipStatus::Unresolved
        );
        sim::settle().await;
    }
    assert_eq!(fake.lease_read_calls.borrow().len(), 1);
    assert_eq!(fake.lease_read_failures.borrow().len(), 1);
    open.send(()).expect("LIST is still pending");
    listing.await.expect("LIST completed");
    for _ in 0..8 {
        assert_eq!(
            claim.ownership_status("ns"),
            NamespaceOwnershipStatus::Unresolved
        );
        sim::settle().await;
    }
    assert_eq!(fake.lease_read_calls.borrow().len(), 1);
    assert_eq!(fake.lease_read_failures.borrow().len(), 1);
    // Uncontended renewal can restore authority despite the suppression marker.
    claim.renew().await;
    assert!(claim.owns("ns"));
    assert_eq!(fake.lease_read_calls.borrow().len(), 1);
    claim.stop().await;
}

#[test]
fn an_unlisted_overlapping_successful_absence_is_resolved_once() {
    sim::run_local(completed_overlapping_absence(false));
}

#[test]
fn a_listed_overlapping_successful_absence_is_resolved_once() {
    sim::run_local(completed_overlapping_absence(true));
}

#[test]
fn a_failed_get_invalidates_absence_suppression_and_retries_after_its_deadline() {
    sim::run_local(async {
        let (fake, claim, clock) = fixture("");
        let (open, gate) = tokio::sync::oneshot::channel();
        *fake.lease_list_gate.borrow_mut() = Some(gate);
        let claims = claim.clone();
        let listing = tokio::task::spawn_local(async move { claims.refresh_all().await });
        sim::settle().await;
        assert!(!claim.owns("ns"));
        sim::settle().await;
        assert_eq!(fake.lease_read_calls.borrow().len(), 1);
        open.send(()).expect("LIST is pending");
        listing.await.expect("LIST completed");
        assert_eq!(
            claim.ownership_status("ns"),
            NamespaceOwnershipStatus::Unresolved
        );
        // The successful but ambiguous absence is not permanent suppression
        // after an explicit read fails. Its failure starts the same cadence as
        // background failures, without discarding an observed rival.
        fake.lease_read_failures.borrow_mut().push_back(500);
        assert!(claim.holder("ns").await.is_err());
        assert_eq!(fake.lease_read_calls.borrow().len(), 2);
        for _ in 0..8 {
            assert!(!claim.owns("ns"));
            sim::settle().await;
        }
        clock.advance_to(99_999_999_999);
        assert!(!claim.owns("ns"));
        sim::settle().await;
        assert_eq!(fake.lease_read_calls.borrow().len(), 2);
        clock.advance_to(100_000_000_000);
        assert!(!claim.owns("ns"));
        sim::settle().await;
        assert_eq!(fake.lease_read_calls.borrow().len(), 3);
        assert!(
            claim.owns("ns"),
            "fresh non-overlapping GET404 restores authority"
        );
        claim.stop().await;
    });
}

#[test]
fn a_failed_point_read_preserves_a_recorded_live_rival() {
    sim::run_local(async {
        let (fake, claim, _clock) = fixture("");
        set_rival(&fake, true);
        claim.refresh_all().await;
        fake.lease_read_failures.borrow_mut().push_back(500);
        assert!(claim.holder("ns").await.is_err());
        assert_eq!(claim.holder_of("ns"), Some("op-2".to_owned()));
        assert_eq!(
            claim.ownership_status("ns"),
            NamespaceOwnershipStatus::NotOwned
        );
        claim.stop().await;
    });
}

#[test]
fn overlapping_absences_are_uncertainty_not_listed_cache_absence() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("");
        let (list_open, list_gate) = tokio::sync::oneshot::channel();
        *fake.lease_list_gate.borrow_mut() = Some(list_gate);
        let claims = claim.clone();
        let listing = tokio::task::spawn_local(async move { claims.refresh_all().await });
        sim::settle().await;
        let (point_open, point_gate) = tokio::sync::oneshot::channel();
        *fake.lease_read_gate.borrow_mut() = Some(point_gate);
        assert!(!claim.owns("ns"));
        sim::settle().await;
        assert!(fake.lease_list_gate.borrow().is_none());
        assert!(fake.lease_read_gate.borrow().is_none());

        list_open.send(()).expect("LIST is pending");
        listing.await.expect("LIST completed");
        assert_eq!(
            claim.ownership_status("ns"),
            NamespaceOwnershipStatus::Unresolved
        );
        assert!(
            claim.owns("unrelated"),
            "no global throttle on other namespaces"
        );
        point_open.send(()).expect("GET is pending");
        sim::settle().await;
        assert_eq!(
            claim.ownership_status("ns"),
            NamespaceOwnershipStatus::Unresolved
        );
        claim.renew().await;
        assert!(
            claim.owns("ns"),
            "non-overlapping LIST recovers from uncertainty"
        );
        claim.stop().await;
    });
}

#[test]
fn overlapping_lists_cannot_restore_authority_over_a_failed_list() {
    for delayed_failure in [false, true] {
        sim::run_local(async move {
            let (fake, claim, _sim) = fixture("");
            if delayed_failure {
                fake.lease_list_failures.borrow_mut().push_back(500);
            }
            let (open, gate) = tokio::sync::oneshot::channel();
            *fake.lease_list_gate.borrow_mut() = Some(gate);
            let claims = claim.clone();
            let listing = tokio::task::spawn_local(async move { claims.refresh_all().await });
            sim::settle().await;
            assert!(fake.lease_list_gate.borrow().is_none());
            if !delayed_failure {
                fake.lease_list_failures.borrow_mut().push_back(500);
            }
            claim.refresh_all().await;
            assert!(!claim.owns("ns"));
            open.send(()).expect("older LIST is pending");
            listing.await.expect("older LIST completed");
            assert!(
                !claim.owns("ns"),
                "neither completion order reopens authority"
            );
            sim::settle().await;
            claim.renew().await;
            assert!(claim.owns("ns"), "a later non-overlapping LIST recovers");
            claim.stop().await;
        });
    }
}

#[test]
fn a_cancelled_list_does_not_leave_a_permanent_overlap() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("");
        let (_open, gate) = tokio::sync::oneshot::channel();
        *fake.lease_list_gate.borrow_mut() = Some(gate);
        let claims = claim.clone();
        let listing = tokio::task::spawn_local(async move { claims.refresh_all().await });
        sim::settle().await;
        assert!(fake.lease_list_gate.borrow().is_none());
        assert!(!claim.owns("ns"));
        sim::settle().await;
        assert_eq!(fake.lease_read_calls.borrow().len(), 1);
        listing.abort();
        assert!(
            listing
                .await
                .expect_err("LIST was cancelled")
                .is_cancelled()
        );
        claim.refresh_all().await;
        assert!(
            claim.owns("ns"),
            "dropped read tokens cannot poison later proof"
        );
        claim.stop().await;
    });
}

#[test]
fn failed_point_reads_back_off_across_bursts_and_failed_lists_then_heal() {
    for code in [403, 500] {
        sim::run_local(async move {
            let (fake, claim, clock) = fixture("");
            fake.lease_list_failures.borrow_mut().push_back(code);
            claim.refresh_all().await;
            fake.lease_read_failures.borrow_mut().push_back(code);
            assert_eq!(
                claim.ownership_status("ns"),
                NamespaceOwnershipStatus::Unresolved
            );
            sim::settle().await;
            assert_eq!(fake.lease_read_calls.borrow().as_slice(), &["ns"]);

            // A failed namespace does not prevent unrelated point reads.
            assert!(!claim.owns("unrelated"));
            sim::settle().await;
            assert_eq!(
                fake.lease_read_calls.borrow().as_slice(),
                &["ns", "unrelated"]
            );
            fake.lease_read_failures.borrow_mut().push_back(code);
            for _ in 0..8 {
                fake.lease_list_failures.borrow_mut().push_back(code);
                claim.refresh_all().await;
                for _ in 0..8 {
                    assert!(!claim.owns("ns"));
                }
                sim::settle().await;
            }
            assert_eq!(
                fake.lease_read_calls.borrow().len(),
                2,
                "failed LISTs retain retry deadlines"
            );
            assert_eq!(fake.lease_read_failures.borrow().len(), 1);
            clock.advance_to(99_999_999_999);
            assert!(!claim.owns("ns"));
            sim::settle().await;
            assert_eq!(
                fake.lease_read_calls.borrow().len(),
                2,
                "not due before renewal cadence"
            );

            clock.advance_to(100_000_000_000);
            assert!(!claim.owns("ns"));
            sim::settle().await;
            assert_eq!(
                fake.lease_read_calls.borrow().len(),
                3,
                "one retry at the boundary"
            );
            assert!(fake.lease_read_failures.borrow().is_empty());
            for _ in 0..8 {
                assert!(!claim.owns("ns"));
                sim::settle().await;
            }
            assert_eq!(
                fake.lease_read_calls.borrow().len(),
                3,
                "a failed retry starts a new deadline"
            );

            // The API heals. A later scheduled retry still discovers the rival,
            // without substituting point proof for the required global LIST.
            set_rival(&fake, true);
            clock.advance_to(200_000_000_000);
            assert!(!claim.owns("ns"));
            sim::settle().await;
            assert_eq!(fake.lease_read_calls.borrow().len(), 4);
            assert_eq!(claim.holder_of("ns"), Some("op-2".to_owned()));
            assert_eq!(
                claim.ownership_status("ns"),
                NamespaceOwnershipStatus::Unresolved
            );
            for _ in 0..8 {
                assert!(!claim.owns("ns"));
                sim::settle().await;
            }
            assert_eq!(
                fake.lease_read_calls.borrow().len(),
                4,
                "success is cached while unlisted"
            );
            claim.renew().await;
            assert_eq!(
                claim.ownership_status("ns"),
                NamespaceOwnershipStatus::NotOwned
            );
            set_rival(&fake, false);
            claim.renew().await;
            assert!(claim.owns("ns"), "a healed LIST restores global authority");
            claim.stop().await;
        });
    }
}

#[test]
fn a_healed_point_retry_restores_listed_authority_without_waiting_for_another_list() {
    sim::run_local(async {
        let (fake, claim, clock) = fixture("");
        claim.refresh_all().await;
        fake.lease_read_failures.borrow_mut().push_back(500);
        assert!(claim.owns("ns"), "initial LIST supplies the fallback");
        sim::settle().await;
        assert_eq!(
            claim.ownership_status("ns"),
            NamespaceOwnershipStatus::Unresolved
        );
        for _ in 0..8 {
            assert!(!claim.owns("ns"));
            sim::settle().await;
        }
        assert_eq!(fake.lease_read_calls.borrow().len(), 1);
        clock.advance_to(100_000_000_000);
        assert!(!claim.owns("ns"), "a due retry is still pending");
        sim::settle().await;
        assert_eq!(fake.lease_read_calls.borrow().len(), 2);
        assert!(
            claim.owns("ns"),
            "fresh 404 proof restores listed authority"
        );
        claim.stop().await;
    });
}

#[test]
fn a_global_operator_releases_a_namespace_a_scoped_operator_claims_after_the_list() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("");
        claim.start(&[]).await.expect("start");
        // The completed LIST supplies fallback while the point read resolves.
        resolve_listed_global_miss(&fake, &claim, "ns").await;
        assert!(
            claim.owns("ns"),
            "global owns the resolved unclaimed namespace"
        );
        // A scoped operator claims "ns" after the list: the dual-ownership
        // race. The global operator's renewal re-lists and defers.
        fake.leases.borrow_mut().insert(
            "ns".to_owned(),
            lease_body("op-2", "2026-10-26T00:00:00.000000Z", 300),
        );
        claim.renew().await;
        assert!(!claim.owns("ns"), "the scoped claim wins the race");
        assert_eq!(claim.holder_of("ns"), Some("op-2".to_owned()));
        claim.stop().await;
    });
}

#[test]
fn a_global_operator_fails_closed_when_the_first_list_is_forbidden() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("");
        // The startup list is RBAC-denied: `refresh_all` fails closed and
        // leaves `listed` unset, so a cache miss cannot assume ownership.
        fake.lease_list_failures.borrow_mut().push_back(403);
        claim
            .start(&[])
            .await
            .expect("start tolerates a failed list");
        assert_eq!(
            claim.ownership_status("ns"),
            NamespaceOwnershipStatus::Unresolved,
            "an unlisted namespace is not assumed owned after a 403"
        );
        sim::settle().await;
        assert_eq!(fake.lease_read_calls.borrow().as_slice(), &["ns"]);
        assert_eq!(
            claim.ownership_status("ns"),
            NamespaceOwnershipStatus::Unresolved,
            "a completed point 404 cannot replace the denied LIST"
        );
        // Only a healed, uncontended LIST reopens the global gate.
        claim.renew().await;
        assert_eq!(
            claim.ownership_status("ns"),
            NamespaceOwnershipStatus::Owned
        );
        assert!(fake.patch_calls.borrow().is_empty());
        claim.stop().await;
    });
}

#[test]
fn scoped_admission_distinguishes_out_of_scope_from_an_unresolved_claim() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("op-1");
        assert_eq!(claim.holder("other").await.expect("unclaimed"), None);
        assert_eq!(
            claim.ownership_status("other"),
            NamespaceOwnershipStatus::NotOwned,
            "a confirmed unclaimed namespace outside this scoped claim is a handler mismatch"
        );

        claim.acquire("ns").await.expect("acquired");
        fake.lease_read_failures.borrow_mut().push_back(500);
        fake.lease_create_failures.borrow_mut().push_back(500);
        claim.renew().await;
        assert_eq!(
            claim.ownership_status("ns"),
            NamespaceOwnershipStatus::Unresolved,
            "a failed renewal of our own claim is an ownership outage"
        );
    });
}

#[test]
fn a_failed_global_refresh_withdraws_cached_ownership_until_a_list_succeeds() {
    sim::run_local(async {
        let (fake, claim, _sim) = fixture("");
        claim.start(&[]).await.expect("successful initial list");
        resolve_listed_global_miss(&fake, &claim, "ns").await;

        fake.lease_list_failures.borrow_mut().push_back(403);
        claim.renew().await;
        assert!(
            !claim.owns("ns"),
            "a failed list immediately withdraws previously cached authority"
        );

        // Even if an already-scheduled or newly scheduled point read succeeds,
        // it cannot stand in for the failed authoritative cluster-wide list.
        sim::settle().await;
        assert!(
            !claim.owns("ns"),
            "cached or point-read authority stays inactive while listed is false"
        );

        claim.renew().await;
        assert!(
            claim.owns("ns"),
            "a later successful list restores the global fallback role"
        );
        claim.stop().await;
    });
}

#[test]
fn startup_scope_validation_matches_the_python_message() {
    let error = validate_startup_scope("op-1", &[]).expect_err("rejected");
    assert_eq!(
        error.to_string(),
        "operator.id is set to 'op-1' but no watchNamespaces are configured -- a scoped \
         operator must have at least one namespace to claim"
    );
}

#[test]
fn completed_refresh_task_handles_are_reaped_on_the_next_miss_or_renewal() {
    sim::run_local(async {
        let (_fake, claim, _sim) = fixture("op-1");
        // Every ownership-cache miss spawns a background holder refresh and
        // answers the scoped operator's role-safe default (not owned).
        for i in 0..40 {
            assert!(!claim.owns(&format!("team-{i}")));
        }
        sim::settle().await;
        // All forty refreshes have completed; their handles are retained
        // only until the next miss or renewal reaps them.
        assert_eq!(claim.refresh_task_count(), 40);
        assert!(!claim.owns("team-fresh"));
        assert_eq!(
            claim.refresh_task_count(),
            1,
            "a new miss reaps the completed handles before spawning its own"
        );
        sim::settle().await;
        claim.renew().await;
        assert_eq!(
            claim.refresh_task_count(),
            0,
            "the renewal tick reaps what the misses left behind"
        );
        claim.stop().await;
    });
}

#[test]
fn admission_resolution_awaits_the_cache_miss_read_and_stays_fail_closed() {
    sim::run_local(async {
        // Global, after a successful inventory: the first object in an
        // uncached, un-leased namespace resolves in one awaited read.
        let (fake, claim, _sim) = fixture("");
        claim.refresh_all().await;
        assert_eq!(
            claim.resolve_ownership_status("late-namespace").await,
            NamespaceOwnershipStatus::Owned,
            "an actual Lease 404 proves the namespace unclaimed"
        );
        // A scoped claim created after the inventory is still honored.
        fake.leases.borrow_mut().insert(
            "rival-namespace".to_owned(),
            lease_body("rival", "2026-10-26T00:00:00.000000Z", 300),
        );
        assert_eq!(
            claim.resolve_ownership_status("rival-namespace").await,
            NamespaceOwnershipStatus::NotOwned
        );
        // A failed read is missing proof, not absence.
        fake.lease_read_failures.borrow_mut().push_back(500);
        assert_eq!(
            claim.resolve_ownership_status("failed-namespace").await,
            NamespaceOwnershipStatus::Unresolved
        );
        assert!(
            fake.patch_calls.borrow().is_empty(),
            "global writes nothing"
        );
        claim.stop().await;

        // Global without a successful inventory never resolves to owned.
        let (fake, claim, _sim) = fixture("");
        fake.lease_list_failures.borrow_mut().push_back(500);
        claim.refresh_all().await;
        assert_eq!(
            claim.resolve_ownership_status("late-namespace").await,
            NamespaceOwnershipStatus::Unresolved
        );
        claim.stop().await;

        // Scoped without the Lease: a definite mismatch, never ownership.
        let (_fake, claim, _sim) = fixture("op-1");
        assert_eq!(
            claim.resolve_ownership_status("ns").await,
            NamespaceOwnershipStatus::NotOwned
        );
        claim.stop().await;
    });
}
