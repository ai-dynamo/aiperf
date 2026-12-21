// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared real pinned-TLS server and admission fixtures for artifact integration suites.

use aiperf_core::protocol::controller::ArtifactTlsIdentity;
use aiperf_engine::distributed::artifact_shipping::ArtifactUploadServer;
use aiperf_engine::distributed::artifact_shipping::probe::{
    Bearer as ArtifactBearer, Client as ArtifactChannelClient,
    Registrar as ArtifactChannelRegistrar,
};
use std::collections::HashSet;
use std::sync::Arc;

pub(super) struct SecureServerFixture {
    pub(super) _temporary: tempfile::TempDir,
    pub(super) server: ArtifactUploadServer,
    pub(super) clients: Vec<ArtifactChannelClient>,
}

impl SecureServerFixture {
    pub(super) fn client(&self, worker_group_id: usize) -> &ArtifactChannelClient {
        &self.clients[worker_group_id]
    }
}

pub(super) struct UnregisteredSecureServerFixture {
    pub(super) _temporary: tempfile::TempDir,
    pub(super) server: ArtifactUploadServer,
    pub(super) registrar: ArtifactChannelRegistrar,
}

pub(super) async fn unregistered_secure_server_fixture(
    worker_group_count: u32,
) -> UnregisteredSecureServerFixture {
    let temporary = tempfile::tempdir().unwrap();
    let server = ArtifactUploadServer::start(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        temporary.path().join("landed"),
        HashSet::new(),
        worker_group_count,
    )
    .await
    .unwrap();
    let registrar = server.registrar_for_probe();
    UnregisteredSecureServerFixture {
        _temporary: temporary,
        server,
        registrar,
    }
}

pub(super) async fn secure_server_fixture(worker_group_count: u32) -> SecureServerFixture {
    let fixture = unregistered_secure_server_fixture(worker_group_count).await;
    let authority = fixture.server.local_addr().to_string();
    let mut clients = Vec::with_capacity(worker_group_count as usize);
    for worker_group_id in 0..worker_group_count {
        let bearer = ArtifactBearer::from_test_bytes([worker_group_id as u8 + 1; 32]);
        let plan = fixture
            .registrar
            .prepare(worker_group_id, bearer.digest_bytes())
            .unwrap();
        plan.commit();
        clients.push(
            ArtifactChannelClient::new(
                authority.clone(),
                fixture.registrar.server_config(),
                bearer,
            )
            .unwrap(),
        );
    }
    SecureServerFixture {
        _temporary: fixture._temporary,
        server: fixture.server,
        clients,
    }
}

pub(super) fn test_client(
    server: &ArtifactUploadServer,
    worker_group_id: u32,
) -> ArtifactChannelClient {
    let bearer = ArtifactBearer::from_test_bytes([worker_group_id as u8 + 1; 32]);
    let registrar = server.registrar_for_probe();
    registrar
        .prepare(worker_group_id, bearer.digest_bytes())
        .unwrap()
        .commit();
    ArtifactChannelClient::new(
        server.local_addr().to_string(),
        registrar.server_config(),
        bearer,
    )
    .unwrap()
}

pub(super) fn unreachable_test_client() -> ArtifactChannelClient {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let tls = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(rustls::RootCertStore::empty())
        .with_no_client_auth();
    ArtifactChannelClient::with_tls("127.0.0.1:1".to_owned(), Arc::new(tls))
}
