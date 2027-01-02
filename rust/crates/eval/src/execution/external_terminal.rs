// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terminal exchange supervision with original caller deadline and cleanup custody.

use crate::execution::contracts::capture_evidence::ExternalTerminalReceipt;
use crate::execution::contracts::external_driver::ExternalTrialSession;
use crate::model::wire::execution_error::EvalExecutionError;
use std::time::Duration;

/// EOF failure does not skip cleanup. The original deadline is rechecked only
/// after terminal success and cleanup, retaining primary/cleanup error ordering.
pub async fn finish_terminal_session<T>(
    mut outcome: Result<ExternalTerminalReceipt, EvalExecutionError>,
    session: &mut dyn ExternalTrialSession,
    check_deadline: impl FnOnce() -> Result<(), EvalExecutionError>,
    after_terminal: impl AsyncFnOnce(ExternalTerminalReceipt) -> Result<T, EvalExecutionError>,
) -> Result<T, EvalExecutionError> {
    // On a successful terminal exchange, give the Driver a bounded natural-exit
    // window before any kill: close its stdin so the `for line in sys.stdin`
    // loop observes EOF and exits cleanly (status 0). A driver that ignores EOF
    // is left running for the cancel_and_reap fallback below. The reap is
    // idempotent with the stdin-close: a driver that already exited cleanly is
    // observed as a natural exit; one that ignored EOF is killed and reaped.
    if outcome.is_ok() {
        let _ = session
            .close_stdin_and_await_exit(TERMINAL_EXIT_GRACE)
            .await;
    }
    let cleanup = session.cancel_and_reap().await;
    if outcome.is_ok()
        && let Err(error) = check_deadline()
    {
        outcome = Err(error);
    }
    match (outcome, cleanup) {
        (Ok(receipt), Ok(())) => after_terminal(receipt).await,
        (Ok(_), Err(error)) | (Err(error), Ok(())) => Err(error),
        (Err(primary), Err(cleanup)) => Err(EvalExecutionError::CleanupFailure {
            primary: Box::new(primary),
            cleanup: Box::new(cleanup),
        }),
    }
}

/// Bounded grace for the Driver to observe stdin EOF and exit cleanly after a
/// successful terminal exchange, before the kill-and-reap teardown.
const TERMINAL_EXIT_GRACE: Duration = Duration::from_secs(2);
