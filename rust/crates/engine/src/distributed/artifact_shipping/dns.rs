// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! DNS recovery alone spends the shared budget; healthy transfer time does not.

use std::io;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

const LOOKUP_TIMEOUT: Duration = Duration::from_secs(30);

type ArtifactResolution =
    std::pin::Pin<Box<dyn std::future::Future<Output = io::Result<Vec<SocketAddr>>> + Send>>;
pub(super) type ArtifactResolver = Arc<dyn Fn(String) -> ArtifactResolution + Send + Sync>;

pub(super) fn artifact_resolver() -> ArtifactResolver {
    Arc::new(|authority| {
        Box::pin(async move {
            tokio::net::lookup_host(authority)
                .await
                .map(|addresses| addresses.collect())
        })
    })
}

#[derive(Clone)]
pub(super) struct DnsRecoveryBudget(Arc<parking_lot::Mutex<Duration>>);

impl DnsRecoveryBudget {
    pub(super) fn new(duration: Duration) -> Self {
        Self(Arc::new(parking_lot::Mutex::new(duration)))
    }

    fn remaining(&self) -> Duration {
        *self.0.lock()
    }

    fn charge(&self, duration: Duration) -> Duration {
        let mut remaining = self.0.lock();
        *remaining = remaining.saturating_sub(duration);
        *remaining
    }
}

pub(super) async fn resolve(
    authority: &str,
    resolver: &ArtifactResolver,
    budget: Option<&DnsRecoveryBudget>,
) -> anyhow::Result<Vec<SocketAddr>> {
    let standalone = DnsRecoveryBudget::new(LOOKUP_TIMEOUT);
    let budget = budget.unwrap_or(&standalone);
    let mut initial = true;
    let mut backoff = Duration::from_millis(25);
    loop {
        let remaining = budget.remaining();
        if !initial && remaining.is_zero() {
            anyhow::bail!("artifact server DNS recovery budget exhausted");
        }
        // Every new connection may make one healthy lookup even with zero
        // recovery budget. Failed lookups and retries consume the allowance.
        let limit = if initial {
            LOOKUP_TIMEOUT
        } else {
            LOOKUP_TIMEOUT.min(remaining)
        };
        let started = tokio::time::Instant::now();
        let result = tokio::time::timeout(limit, resolver(authority.to_owned())).await;
        if let Ok(Ok(addresses)) = result
            && !addresses.is_empty()
        {
            if !initial {
                budget.charge(started.elapsed());
            }
            return Ok(addresses);
        }
        // Failed lookup time and retry backoff share one allowance across files
        // and /done. Never expose raw resolver errors or the requested authority.
        let remaining = budget.charge(started.elapsed());
        if remaining.is_zero() {
            anyhow::bail!("artifact server DNS recovery budget exhausted");
        }
        let started = tokio::time::Instant::now();
        tokio::time::sleep(backoff.min(remaining)).await;
        budget.charge(started.elapsed());
        backoff = (backoff * 2).min(Duration::from_millis(250));
        initial = false;
    }
}
