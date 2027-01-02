// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded fatal state for lossless reports whose runtime callbacks cannot return errors.

use std::cell::Cell;

use anyhow::{Result, ensure};
use tokio::sync::Notify;

#[derive(Default)]
pub(super) struct ReportFailure {
    is_failed: Cell<bool>,
    changed: Notify,
}

impl ReportFailure {
    pub(super) fn check(&self) -> Result<()> {
        ensure!(
            !self.is_failed.get(),
            "lossless credit report failed or was cancelled; run cannot continue"
        );
        Ok(())
    }

    pub(super) fn pending(&self) -> LosslessSubmission<'_> {
        LosslessSubmission {
            failure: self,
            is_complete: false,
        }
    }

    pub(super) async fn wait(&self) {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            let _ = changed.as_mut().enable();
            if self.is_failed.get() {
                return;
            }
            changed.await;
        }
    }
}

pub(super) struct LosslessSubmission<'a> {
    failure: &'a ReportFailure,
    is_complete: bool,
}

impl LosslessSubmission<'_> {
    pub(super) fn complete(mut self) {
        self.is_complete = true;
    }
}

impl Drop for LosslessSubmission<'_> {
    fn drop(&mut self) {
        if !self.is_complete && !self.failure.is_failed.replace(true) {
            self.failure.changed.notify_waiters();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn successful_submission_is_not_a_failure() {
        let failure = ReportFailure::default();
        failure.pending().complete();
        failure.check().unwrap();
    }

    #[tokio::test]
    async fn dropped_submission_wakes_an_existing_waiter_and_future_waiters() {
        let failure = ReportFailure::default();
        let pending = failure.pending();
        let wait = failure.wait();
        tokio::pin!(wait);
        assert!(
            std::future::poll_fn(|cx| {
                std::task::Poll::Ready(std::future::Future::poll(wait.as_mut(), cx).is_pending())
            })
            .await
        );
        drop(pending);
        use futures::FutureExt;
        assert!(failure.wait().now_or_never().is_some());
        assert!(wait.now_or_never().is_some());
        assert!(failure.check().is_err());
    }
}
