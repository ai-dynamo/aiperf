// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scoped, portable bookkeeping for executor-owned thread lifecycle proofs.

use std::cell::RefCell;
use std::sync::Arc;
use std::thread::ThreadId;

use parking_lot::Mutex;

/// Executor-owned thread role, independent of operating-system thread names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadRole {
    /// Request execution reactor.
    Execution,
    /// Sibling capture reactor.
    RecordProcessor,
}

/// An observed start or completed join of an actual owned thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadEvent {
    /// The thread entered its owned closure.
    Started(ThreadRole, ThreadId),
    /// Its owner completed the native thread join, including failed threads.
    Joined(ThreadId),
}

/// Run-scoped event collection; unrelated concurrent runs never share a census.
///
/// An append-only log: a push cannot leave a torn entry, so the lock is the
/// non-poisoning `parking_lot` mutex.
#[derive(Clone, Default)]
pub struct ThreadInventory(Arc<Mutex<Vec<ThreadEvent>>>);

thread_local! {
    static CURRENT: RefCell<Option<ThreadInventory>> = const { RefCell::new(None) };
}

impl ThreadInventory {
    /// Observe only threads constructed by this synchronous run entrypoint.
    pub fn observe<T>(&self, operation: impl FnOnce() -> T) -> T {
        struct Restore(Option<ThreadInventory>);
        impl Drop for Restore {
            fn drop(&mut self) {
                CURRENT.with(|current| *current.borrow_mut() = self.0.take());
            }
        }
        let previous = CURRENT.with(|current| current.replace(Some(self.clone())));
        let _restore = Restore(previous);
        operation()
    }

    /// Observe each poll without leaving thread-local state installed while suspended.
    #[cfg(any(test, feature = "test-util"))]
    pub async fn observe_future<T>(&self, operation: impl std::future::Future<Output = T>) -> T {
        let mut operation = std::pin::pin!(operation);
        std::future::poll_fn(|cx| self.observe(|| operation.as_mut().poll(cx))).await
    }

    /// Copy the event log after the run returns and joins its infrastructure.
    pub fn events(&self) -> Vec<ThreadEvent> {
        self.0.lock().clone()
    }

    /// Record entry into an owned executor or capture thread.
    #[doc(hidden)]
    pub fn started(&self, role: ThreadRole) {
        self.0
            .lock()
            .push(ThreadEvent::Started(role, std::thread::current().id()));
    }
}

/// Retain the current run-scoped inventory when creating a sibling thread.
#[doc(hidden)]
pub fn current() -> Option<ThreadInventory> {
    CURRENT.with(|current| current.borrow().clone())
}

/// Record completion of an owned native thread join.
#[doc(hidden)]
pub fn joined(id: ThreadId) {
    if let Some(inventory) = current() {
        inventory.0.lock().push(ThreadEvent::Joined(id));
    }
}

/// Install a retained inventory only for the synchronous operation.
#[doc(hidden)]
pub fn observe<T>(inventory: Option<ThreadInventory>, operation: impl FnOnce() -> T) -> T {
    match inventory {
        Some(inventory) => inventory.observe(operation),
        None => operation(),
    }
}
