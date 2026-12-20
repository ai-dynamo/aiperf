// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamic Velo discovery from the application's committed admission roster.

use std::sync::Arc;

use futures::future::BoxFuture;
use velo_ext::{InstanceId, PeerDiscovery, PeerInfo, WorkerId};

use crate::distributed::admitted_session::AdmittedSessionGuard;

/// No independently mutable discovery table: reservations are invisible and
/// committed additions are immediately discoverable through the same guard.
pub(crate) struct HubDiscovery {
    guard: Arc<AdmittedSessionGuard>,
}

impl HubDiscovery {
    pub(crate) fn new(guard: Arc<AdmittedSessionGuard>) -> Arc<Self> {
        Arc::new(Self { guard })
    }
}

impl PeerDiscovery for HubDiscovery {
    fn discover_by_worker_id(
        &self,
        worker_id: WorkerId,
    ) -> BoxFuture<'_, anyhow::Result<PeerInfo>> {
        Box::pin(async move {
            let mut matches = self
                .guard
                .admitted_peers()
                .into_iter()
                .filter(|peer| peer.worker_id() == worker_id);
            let peer = matches
                .next()
                .ok_or_else(|| anyhow::anyhow!("peer is not admitted"))?;
            anyhow::ensure!(
                matches.next().is_none(),
                "admitted worker identity is ambiguous"
            );
            Ok(peer)
        })
    }

    fn discover_by_instance_id(
        &self,
        instance_id: InstanceId,
    ) -> BoxFuture<'_, anyhow::Result<PeerInfo>> {
        Box::pin(async move {
            self.guard
                .admitted_peers()
                .into_iter()
                .find(|peer| peer.instance_id() == instance_id)
                .ok_or_else(|| anyhow::anyhow!("peer is not admitted"))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::join::MemberId;
    use aiperf_core::protocol::controller::join::TrustMode;

    #[tokio::test]
    async fn discoveries_share_commit_visibility_and_never_publish_reservations() {
        let guard = AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap();
        let discovery = HubDiscovery::new(Arc::clone(&guard));
        let peer = PeerInfo::new(
            InstanceId::new_v4(),
            velo_ext::WorkerAddress::from_encoded(vec![0x80]),
        );
        assert!(
            discovery
                .discover_by_instance_id(peer.instance_id())
                .await
                .is_err()
        );
        let reservation = guard
            .prepare(MemberId::WorkerGroup(0), [1; 16], peer.clone(), None)
            .unwrap();
        assert!(
            discovery
                .discover_by_worker_id(peer.worker_id())
                .await
                .is_err()
        );
        drop(reservation);
        assert!(
            discovery
                .discover_by_instance_id(peer.instance_id())
                .await
                .is_err()
        );
        guard
            .prepare(MemberId::WorkerGroup(0), [1; 16], peer.clone(), None)
            .unwrap()
            .commit();
        assert_eq!(
            discovery
                .discover_by_instance_id(peer.instance_id())
                .await
                .unwrap(),
            peer
        );
        assert_eq!(
            discovery
                .discover_by_worker_id(peer.worker_id())
                .await
                .unwrap(),
            peer
        );
    }
}
