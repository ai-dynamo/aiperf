// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-owned artifact I/O: cancellation requests cleanup; shutdown awaits it.

use aiperf_workloads::agent::api::environment::{EnvironmentReaper, PendingWork};
use std::{
    cell::RefCell,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

thread_local! {
    static CANCELLED: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

struct CancellationScope(Option<Arc<AtomicBool>>);
impl Drop for CancellationScope {
    fn drop(&mut self) {
        CANCELLED.with(|slot| *slot.borrow_mut() = self.0.take());
    }
}

pub(crate) fn checkpoint() -> Result<(), String> {
    if CANCELLED.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }) {
        Err("artifact I/O cancelled".into())
    } else {
        Ok(())
    }
}

struct Delivery<R: Send + 'static> {
    result: Option<Result<R, String>>,
    pending: Option<PendingWork>,
}
impl<R: Send + 'static> Delivery<R> {
    fn accept(mut self) -> Result<R, String> {
        self.result
            .take()
            .ok_or_else(|| "missing artifact I/O result".to_owned())?
    }
}
impl<R: Send + 'static> Drop for Delivery<R> {
    fn drop(&mut self) {
        if let Some(result) = self.result.take() {
            let pending = self.pending.take();
            tokio::task::spawn_local(async move {
                let _ = tokio::task::spawn_blocking(move || drop(result)).await;
                drop(pending);
            });
        }
    }
}

pub(crate) async fn run<R, F>(reaper: &Rc<EnvironmentReaper>, work: F) -> Result<R, String>
where
    R: Send + 'static,
    F: FnOnce() -> Result<R, String> + Send + 'static,
{
    let pending = reaper.register_pending_work();
    let cancelled = Arc::new(AtomicBool::new(false));
    let (mut sender, receiver) = tokio::sync::oneshot::channel();
    tokio::task::spawn_local(async move {
        let flag = cancelled.clone();
        let mut worker = tokio::task::spawn_blocking(move || {
            let _scope = CancellationScope(CANCELLED.with(|slot| slot.replace(Some(flag))));
            checkpoint()?;
            let result = work();
            checkpoint()?;
            result
        });
        let result = tokio::select! {
            result = &mut worker => result.map_err(|_| "artifact I/O worker failed".to_owned()).and_then(|result| result),
            _ = sender.closed() => {
                cancelled.store(true, Ordering::Release);
                let result = worker.await;
                let _ = tokio::task::spawn_blocking(move || drop(result)).await;
                drop(pending);
                return;
            }
        };
        let _ = sender.send(Delivery {
            result: Some(result),
            pending: Some(pending),
        });
    });
    receiver
        .await
        .map_err(|_| "artifact I/O supervisor failed".to_owned())?
        .accept()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runs::trial::frozen_clock::FrozenClock;

    #[tokio::test(flavor = "current_thread")]
    async fn unaccepted_delivery_keeps_drain_pending_until_off_thread_cleanup() {
        use std::future::Future;
        struct Cleanup {
            started: Arc<AtomicBool>,
            release: Arc<AtomicBool>,
            local_thread: std::thread::ThreadId,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                assert_ne!(self.local_thread, std::thread::current().id());
                self.started.store(true, Ordering::Release);
                while !self.release.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            }
        }
        tokio::task::LocalSet::new()
            .run_until(async {
                let reaper = EnvironmentReaper::new(FrozenClock::new(), 1, 1_000_000_000);
                let started = Arc::new(AtomicBool::new(false));
                let release = Arc::new(AtomicBool::new(false));
                let delivery = Delivery {
                    result: Some(Ok(Cleanup {
                        started: started.clone(),
                        release: release.clone(),
                        local_thread: std::thread::current().id(),
                    })),
                    pending: Some(reaper.register_pending_work()),
                };
                // This is the successful-send, received-but-not-accepted race.
                let (sender, receiver) = tokio::sync::oneshot::channel();
                assert!(sender.send(delivery).is_ok());
                drop(receiver);
                while !started.load(Ordering::Acquire) {
                    tokio::task::yield_now().await;
                }
                let mut draining = Box::pin(reaper.drain());
                let mut context = std::task::Context::from_waker(std::task::Waker::noop());
                assert!(draining.as_mut().poll(&mut context).is_pending());
                release.store(true, Ordering::Release);
                draining.await;
            })
            .await;
    }

    #[test]
    fn panic_restores_the_blocking_thread_cancellation_scope() {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap()
            .block_on(tokio::task::LocalSet::new().run_until(async {
                let reaper = EnvironmentReaper::new(FrozenClock::new(), 1, 1_000_000_000);
                assert!(
                    run::<(), _>(&reaper, || panic!("injected artifact failure"))
                        .await
                        .is_err()
                );
                tokio::task::spawn_blocking(|| {
                    CANCELLED.with(|slot| assert!(slot.borrow().is_none()))
                })
                .await
                .unwrap();
                assert_eq!(run(&reaper, || Ok(42)).await.unwrap(), 42);
                reaper.drain().await;
            }));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn abandoned_io_is_cancelled_and_joined_before_worker_drain_returns() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let reaper = EnvironmentReaper::new(FrozenClock::new(), 1, 1_000_000_000);
                let started = Arc::new(AtomicBool::new(false));
                let finished = Arc::new(AtomicBool::new(false));
                let (started_worker, finished_worker) = (started.clone(), finished.clone());
                let owner = reaper.clone();
                let task = tokio::task::spawn_local(async move {
                    run(&owner, move || {
                        started_worker.store(true, Ordering::Release);
                        while checkpoint().is_ok() {
                            std::thread::yield_now();
                        }
                        finished_worker.store(true, Ordering::Release);
                        Err::<(), _>("cancelled".into())
                    })
                    .await
                });
                while !started.load(Ordering::Acquire) {
                    tokio::task::yield_now().await;
                }
                task.abort();
                let _ = task.await;
                reaper.drain().await;
                assert!(finished.load(Ordering::Acquire));
            })
            .await;
    }
}
