// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native graph report cohort, failure, and registration custody controls.

use super::*;
use aiperf_core::clock::Clock;
use std::task::Poll;
use {
    aiperf_core::request_execution::dispatch::CountReceipt,
    aiperf_core::request_execution::dispatch::IngestReceipt,
    aiperf_core::request_execution::dispatch::PayloadReceipt,
};

fn receipt(uuid: Uuid) -> ReportCompletionReceipt {
    ReportCompletionReceipt {
        uuid,
        counts: CountReceipt::NotRequested,
        ingest: IngestReceipt::NotRequested,
        raw_exchange: PayloadReceipt::NotRequested,
        response_capture: PayloadReceipt::NotRequested,
    }
}

fn drive(body: impl Future<Output = ()> + 'static) {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let pump = clock.drive(Box::pin(body));
    assert!(
        !pump.deadlocked,
        "report lifecycle must finish inside the strict virtual pump"
    );
}

#[test]
fn operation_drain_and_stable_report_cohort_do_not_seal_new_producers() {
    drive(async {
        let reports = GraphTraceReports::default();
        let first = Uuid::from_u128(1);
        let second = Uuid::from_u128(2);
        let registration = reports.register(first).unwrap();
        registration.set_retained_bytes(11);
        registration.operation_finished();
        let (release, held) = tokio::sync::oneshot::channel();
        let (started, running) = tokio::sync::oneshot::channel();
        reports.spawn(registration, async move {
            started.send(()).unwrap();
            held.await.unwrap();
            Ok(receipt(first))
        });
        running.await.unwrap();
        reports.finish_operations().await;
        let barrier = reports.finish_reports();
        tokio::pin!(barrier);
        std::future::poll_fn(|cx| {
            assert!(barrier.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        let registration = reports.register(second).unwrap();
        registration.set_retained_bytes(17);
        registration.operation_finished();
        let (release_second, held_second) = tokio::sync::oneshot::channel();
        reports.spawn(registration, async move {
            held_second.await.unwrap();
            Ok(receipt(second))
        });
        assert_eq!(reports.backlog().pending_reports, 2);
        assert_eq!(reports.backlog().retained_payload_bytes, 28);
        release.send(()).unwrap();
        barrier.await.unwrap();
        assert_eq!(
            reports.backlog().pending_reports,
            1,
            "snapshot excludes the later accepted identity"
        );
        let seal = reports.seal_reports();
        tokio::pin!(seal);
        std::future::poll_fn(|cx| {
            assert!(seal.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        assert!(matches!(
            reports.register(Uuid::from_u128(3)),
            Err(RequestReportError::InvalidLifecycle)
        ));
        release_second.send(()).unwrap();
        seal.await.unwrap();
        reports.finish_reports().await.unwrap();
        let backlog = reports.backlog();
        assert_eq!(backlog.pending_reports, 0);
        assert_eq!(backlog.retained_payload_bytes, 0);
        assert_eq!(backlog.high_water_reports, 2);
        assert_eq!(backlog.high_water_payload_bytes, 28);
    });
}

#[test]
fn first_report_failure_wakes_owner_but_barrier_still_drains_every_accepted_task() {
    drive(async {
        let reports = GraphTraceReports::default();
        let first = reports.register(Uuid::from_u128(4)).unwrap();
        first.operation_finished();
        reports.spawn(first, async { Err(RequestReportError::TaskPanicked) });
        let second_id = Uuid::from_u128(5);
        let second = reports.register(second_id).unwrap();
        second.operation_finished();
        let (release, held) = tokio::sync::oneshot::channel();
        reports.spawn(second, async move {
            held.await.unwrap();
            Ok(receipt(second_id))
        });
        assert_eq!(
            reports.wait_failure().await,
            RequestReportError::TaskPanicked
        );
        let barrier = reports.finish_reports();
        tokio::pin!(barrier);
        std::future::poll_fn(|cx| {
            assert!(
                barrier.as_mut().poll(cx).is_pending(),
                "failure cannot abandon the other accepted report"
            );
            Poll::Ready(())
        })
        .await;
        release.send(()).unwrap();
        assert_eq!(barrier.await, Err(RequestReportError::TaskPanicked));
        assert_eq!(
            reports.seal_reports().await,
            Err(RequestReportError::TaskPanicked)
        );
        assert_eq!(
            reports.finish_reports().await,
            Err(RequestReportError::TaskPanicked)
        );
        assert_eq!(reports.backlog().pending_reports, 0);
    });
}

#[test]
fn completed_report_history_is_reclaimed_between_many_admission_waves() {
    drive(async {
        let reports = GraphTraceReports::default();
        for index in 1..=256 {
            let uuid = Uuid::from_u128(index);
            let registration = reports.register(uuid).unwrap();
            assert!(reports.completions.borrow().len() <= 1);
            assert!(reports.tasks.borrow().len() <= 1);
            registration.set_retained_bytes(17);
            reports.spawn(registration, async move { Ok(receipt(uuid)) });
            tokio::task::yield_now().await;
            assert_eq!(reports.backlog().pending_reports, 0);
        }
        reports.finish_reports().await.unwrap();
        assert!(reports.completions.borrow().is_empty());
        assert!(reports.tasks.borrow().is_empty());
        assert_eq!(
            reports.identities.borrow().len(),
            256,
            "minimal exact-UUID tombstones remain"
        );
        assert!(matches!(
            reports.register(Uuid::from_u128(1)),
            Err(RequestReportError::InvalidLifecycle)
        ));
        assert_eq!(
            reports.seal_reports().await,
            Err(RequestReportError::InvalidLifecycle),
            "a rejected duplicate must not leave a successful report seal"
        );
    });
}

#[cfg(feature = "streaming")]
#[test]
fn single_fire_reports_reclaim_ids_but_active_duplicates_remain_terminal() {
    drive(async {
        let reports = GraphTraceReports::for_single_fire_nodes();
        for index in 1..=256 {
            let uuid = Uuid::from_u128(index);
            let registration = reports.register(uuid).unwrap();
            reports.spawn(registration, async move { Ok(receipt(uuid)) });
            reports.finish_reports().await.unwrap();
            assert!(reports.identities.borrow().is_empty());
        }
        let uuid = Uuid::from_u128(257);
        let registration = reports.register(uuid).unwrap();
        assert!(matches!(
            reports.register(uuid),
            Err(RequestReportError::InvalidLifecycle)
        ));
        reports.spawn(registration, async move { Ok(receipt(uuid)) });
        assert_eq!(
            reports.seal_reports().await,
            Err(RequestReportError::InvalidLifecycle)
        );
        assert_eq!(reports.backlog().pending_reports, 0);
        assert!(reports.identities.borrow().is_empty());
    });
}

#[test]
fn held_admissions_do_not_rescan_the_pending_cohort() {
    drive(async {
        let reports = GraphTraceReports::default();
        let mut releases = Vec::new();
        for index in 1..=512 {
            let uuid = Uuid::from_u128(index);
            let registration = reports.register(uuid).unwrap();
            let (release, held) = tokio::sync::oneshot::channel();
            releases.push(release);
            reports.spawn(registration, async move {
                held.await.unwrap();
                Ok(receipt(uuid))
            });
        }
        assert_eq!(
            reports.reap_sweeps.get(),
            0,
            "no completion credits means no full pending-vector walks"
        );
        assert_eq!(reports.completions.borrow().len(), 512);
        assert_eq!(reports.tasks.borrow().len(), 512);
        for release in releases {
            release.send(()).unwrap();
        }
        reports.finish_reports().await.unwrap();
        assert_eq!(reports.reap_sweeps.get(), 1);
        assert_eq!(reports.completed_since_reap.get(), 0);
        assert!(reports.completions.borrow().is_empty());
        assert!(reports.tasks.borrow().is_empty());
    });
}

#[test]
fn mixed_backlog_consumes_completion_credits_once_and_retains_first_failure() {
    drive(async {
        let reports = GraphTraceReports::default();
        let registrations = (1..=8)
            .map(|id| reports.register(Uuid::from_u128(id)).unwrap())
            .collect::<Vec<_>>();
        for registration in &registrations[..4] {
            registration
                .completion
                .finish(Ok(receipt(registration.completion.uuid)));
        }
        assert_eq!(reports.completed_since_reap.get(), 4);
        let ninth = reports.register(Uuid::from_u128(9)).unwrap();
        assert_eq!(reports.reap_sweeps.get(), 1);
        assert_eq!(reports.completed_since_reap.get(), 0);
        let tenth = reports.register(Uuid::from_u128(10)).unwrap();
        // A duplicate finish is a lifecycle failure, not a new completion credit.
        registrations[0]
            .completion
            .finish(Ok(receipt(Uuid::from_u128(1))));
        assert_eq!(reports.completed_since_reap.get(), 0);
        let eleventh = reports.register(Uuid::from_u128(11)).unwrap();
        assert_eq!(
            reports.reap_sweeps.get(),
            1,
            "consumed credits cannot trigger another sweep"
        );
        for registration in &registrations[4..] {
            registration
                .completion
                .finish(Ok(receipt(registration.completion.uuid)));
        }
        ninth
            .completion
            .finish(Err(RequestReportError::DeliveryClosed));
        tenth.completion.finish(Ok(receipt(Uuid::from_u128(10))));
        eleventh.completion.finish(Ok(receipt(Uuid::from_u128(11))));
        assert_eq!(
            reports.finish_reports().await,
            Err(RequestReportError::InvalidLifecycle)
        );
        assert_eq!(reports.reap_sweeps.get(), 2);
        assert_eq!(reports.completed_since_reap.get(), 0);
        assert!(reports.completions.borrow().is_empty());
        assert_eq!(
            reports.finish_reports().await,
            Err(RequestReportError::InvalidLifecycle)
        );
    });
}

#[test]
fn lost_registration_and_task_panic_leave_explicit_cached_failure() {
    drive(async {
        let reports = GraphTraceReports::default();
        let uuid = Uuid::from_u128(6);
        let registration = reports.register(uuid).unwrap();
        registration.set_retained_bytes(31);
        drop(registration);
        reports.finish_operations().await;
        assert_eq!(
            reports.finish_reports().await,
            Err(RequestReportError::TaskPanicked)
        );
        assert!(matches!(
            reports.register(uuid),
            Err(RequestReportError::InvalidLifecycle)
        ));
        assert_eq!(reports.backlog().retained_payload_bytes, 0);
        let registration = reports.register(Uuid::from_u128(7)).unwrap();
        reports.spawn(registration, async { std::panic::panic_any(()) });
        assert_eq!(
            reports.seal_reports().await,
            Err(RequestReportError::TaskPanicked)
        );
        assert_eq!(reports.backlog().pending_reports, 0);
        assert_eq!(
            reports.retirement_result(),
            Err(RequestReportError::TaskPanicked)
        );
    });
}

#[test]
fn report_failure_and_original_retirement_are_independent_and_repeatable() {
    drive(async {
        for acknowledged in [false, true] {
            let reports = GraphTraceReports::default();
            let registration = reports.register(Uuid::from_u128(8)).unwrap();
            if acknowledged {
                registration.operation_finished();
            }
            reports.spawn(registration, async {
                Err(RequestReportError::DeliveryClosed)
            });
            assert_eq!(
                reports.retirement_result(),
                Err(RequestReportError::InvalidLifecycle)
            );
            for _ in 0..2 {
                reports.finish_operations().await;
                assert_eq!(
                    reports.seal_reports().await,
                    Err(RequestReportError::DeliveryClosed)
                );
                assert_eq!(
                    reports.retirement_result(),
                    if acknowledged {
                        Ok(())
                    } else {
                        Err(RequestReportError::DeliveryClosed)
                    }
                );
            }
        }
    });
}

#[test]
fn acknowledged_report_panic_is_not_actual_owner_panic_or_lost_join() {
    drive(async {
        for owner_panics in [false, true] {
            let reports = GraphTraceReports::default();
            let registration = reports.register(Uuid::from_u128(10)).unwrap();
            registration.operation_finished();
            reports.spawn(registration, async move {
                if owner_panics {
                    std::panic::panic_any(());
                }
                Err(RequestReportError::TaskPanicked)
            });
            for _ in 0..2 {
                assert_eq!(
                    reports.seal_reports().await,
                    Err(RequestReportError::TaskPanicked)
                );
                assert_eq!(
                    reports.retirement_result(),
                    if owner_panics {
                        Err(RequestReportError::TaskPanicked)
                    } else {
                        Ok(())
                    }
                );
            }
        }
        let reports = GraphTraceReports::default();
        let registration = reports.register(Uuid::from_u128(11)).unwrap();
        registration.operation_finished();
        reports.spawn(registration, std::future::pending());
        reports.tasks.borrow()[0].abort();
        assert_eq!(
            reports.seal_reports().await,
            Err(RequestReportError::TaskPanicked)
        );
        assert_eq!(
            reports.retirement_result(),
            Err(RequestReportError::TaskPanicked)
        );
    });
}

#[test]
fn interrupted_seal_retains_actual_task_until_original_owner_joins() {
    drive(async {
        let reports = GraphTraceReports::default();
        let uuid = Uuid::from_u128(9);
        let mut registration = reports.register(uuid).unwrap();
        registration.operation_finished();
        let (release, held) = tokio::sync::oneshot::channel();
        let (published, receipt_published) = tokio::sync::oneshot::channel();
        let completion = registration.completion.clone();
        let guard = ReportTaskGuard {
            completion: completion.clone(),
        };
        registration.owns_registration = false;
        // Publish the real receipt, then park the same task before exit. The
        // sealing observer must now wait on its actual JoinHandle, not a report.
        let task = tokio::task::spawn_local(async move {
            let _guard = guard;
            completion.finish(Ok(receipt(uuid)));
            published.send(()).unwrap();
            held.await.unwrap();
        });
        reports.tasks.borrow_mut().push(task);
        receipt_published.await.unwrap();
        reports.finish_reports().await.unwrap();
        assert_eq!(reports.backlog().pending_reports, 0);
        assert!(reports.completions.borrow().is_empty());
        {
            let seal = reports.seal_reports();
            tokio::pin!(seal);
            std::future::poll_fn(|cx| {
                assert!(seal.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
        }
        assert_eq!(
            reports.tasks.borrow().len(),
            1,
            "dropped join waiter retains the sole handle"
        );
        assert_eq!(
            reports.retirement_result(),
            Err(RequestReportError::InvalidLifecycle)
        );
        release.send(()).unwrap();
        reports.seal_reports().await.unwrap();
        reports.retirement_result().unwrap();
        reports.seal_reports().await.unwrap();
        reports.retirement_result().unwrap();
        assert!(reports.tasks.borrow().is_empty());
    });
}
