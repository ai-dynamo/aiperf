// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reconciling a primary result with secondary resource-shutdown failures.

use anyhow::Result;

/// One owned secondary cleanup failure, independent of the primary error chain.
pub struct ShutdownFailure {
    pub stage: String,
    pub error: anyhow::Error,
}

impl std::fmt::Debug for ShutdownFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ShutdownFailure")
            .field("stage", &self.stage)
            .finish_non_exhaustive()
    }
}

/// Typed cleanup context attached to the original primary anyhow error.
#[derive(Debug)]
pub struct ShutdownFailures {
    pub failures: Vec<ShutdownFailure>,
}

impl std::fmt::Display for ShutdownFailures {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (index, failure) in self.failures.iter().rev().enumerate() {
            if index != 0 {
                formatter.write_str(": ")?;
            }
            write!(
                formatter,
                "{} also failed during shutdown: {:#}",
                failure.stage, failure.error
            )?;
        }
        Ok(())
    }
}

/// Reconcile a primary result with a subsequent resource shutdown, retaining
/// typed secondary failures without replacing or flattening the primary error.
///
/// `label` names the resource being torn down (for example `"accuracy
/// evaluator"` or `"execution backend"`) so both call sites share one match.
pub fn finish_with_shutdown<T>(result: Result<T>, shutdown: Result<()>, label: &str) -> Result<T> {
    match (result, shutdown) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(error)) => Err(error.context(format!("shutting down {label}"))),
        (Err(mut error), Err(shutdown)) => {
            let failure = ShutdownFailure {
                stage: label.to_owned(),
                error: shutdown,
            };
            if let Some(context) = error.downcast_mut::<ShutdownFailures>() {
                context.failures.push(failure);
                Err(error)
            } else {
                Err(error.context(ShutdownFailures {
                    failures: vec![failure],
                }))
            }
        }
    }
}
