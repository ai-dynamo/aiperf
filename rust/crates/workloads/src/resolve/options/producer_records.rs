// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inline-records observation for single-job Kubernetes production.
//!
//! The dataset owner observes effective record sources while it lowers them,
//! and the command host's Kubernetes producer formats failures differently
//! when it saw one. The observation state lives here, at the lowest layer
//! that observes; the host owns the producer scope's diagnostics.
//!
//! The state is thread-local, not task-local: every observation must happen
//! synchronously on the thread that entered the scope.

use std::cell::Cell;

thread_local! {
    // None outside an opted-in synchronous producer; Some records whether
    // that producer actually observed inline source. Never execution authority.
    static PRODUCER_RECORDS: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Run `produce` inside a producer scope and report whether it observed
/// inline records.
///
/// Nested producers share the enclosing scope's provenance: a nested call runs
/// `produce` unchanged and reports `false`, so only the outermost call formats
/// failures. The scope is cleared on return and on unwinding.
pub fn within_producer_scope<T>(produce: impl FnOnce() -> T) -> (T, bool) {
    PRODUCER_RECORDS.with(|state| {
        if state.get().is_some() {
            return (produce(), false);
        }
        struct Reset<'a>(&'a Cell<Option<bool>>);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.set(None);
            }
        }
        state.set(Some(false));
        let _reset = Reset(state);
        let produced = produce();
        let observed = state.get() == Some(true);
        (produced, observed)
    })
}

/// Whether the current thread is inside a producer scope.
pub fn is_producing() -> bool {
    PRODUCER_RECORDS.with(|state| state.get().is_some())
}

/// Record observed source provenance only inside an explicit producer scope.
/// This never admits a source, classifies credentials, or authorizes publication.
pub fn observe_inline_records(present: bool) {
    if present {
        PRODUCER_RECORDS.with(|state| {
            if state.get().is_some() {
                state.set(Some(true));
            }
        });
    }
}

/// Observe typed/effective source before semantic validation, including env
/// overlays. Outside Kubernetes production, do not inspect records at all.
pub fn observe_producer_records(records: Option<&serde_json::value::RawValue>) {
    if is_producing() {
        observe_inline_records(records.is_some_and(|records| records.get().trim() != "null"));
    }
}
