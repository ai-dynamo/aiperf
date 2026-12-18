// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact connection-attributed admission fixture shared by credit proof.

use aiperf_core::protocol::controller::join::TrustMode;
use aiperf_engine::distributed::admitted_session::AdmittedSessionGuard;
use aiperf_engine::distributed::credit::protocol::flow::NegotiatedFlow;
use aiperf_engine::distributed::join::MemberId;
use std::sync::Arc;
use velo::Velo;

pub(super) fn admit_pair(
    controller: &Velo,
    worker: &Velo,
    controller_guard: &Arc<AdmittedSessionGuard>,
    group: u32,
    trust: TrustMode,
    grant: Option<&NegotiatedFlow>,
    is_successor: bool,
) -> anyhow::Result<Arc<AdmittedSessionGuard>> {
    use aiperf_core::protocol::controller::join::RunToken;
    use aiperf_engine::distributed::admitted_session::registration_binding;
    use aiperf_engine::distributed::join::{
        BuildIdentity, CompatibilityDescriptor, JOIN_VERSION, JoinAuthority, JoinRequest,
        RUN_PROTOCOL_VERSION,
    };
    // The messenger caches the exact advertised hello bytes. Velo's combined
    // peer_info() rebuilds an address map and need not serialize identically.
    let controller_peer = controller.messenger().peer_info();
    let worker_peer = worker.messenger().peer_info();
    controller.register_peer(worker_peer.clone())?;
    worker.register_peer(controller_peer.clone())?;
    let worker_guard = AdmittedSessionGuard::worker(trust, group)?;
    let descriptor = CompatibilityDescriptor {
        join_version: JOIN_VERSION,
        run_protocol_version: RUN_PROTOCOL_VERSION,
        build: BuildIdentity {
            source_tree: [1; 32],
            lockfile: [2; 32],
            features: [3; 32],
        },
        capabilities: 1,
        // These fixtures bind optional grants directly to prepared sessions.
        credit_flow: false,
        config_digest: [4; 32],
    };
    let mut request = JoinRequest::new(
        [1; 16],
        MemberId::WorkerGroup(group),
        trust,
        descriptor.clone(),
        registration_binding(&worker_peer, &controller_peer, None)?,
    )?;
    if is_successor {
        // `JoinRequest::new` generates a fresh identity; replacement instead
        // requires the predecessor's derived session before any MAC exchange.
        request.session_id = controller_guard
            .session_id(MemberId::WorkerGroup(group))
            .ok_or_else(|| anyhow::anyhow!("successor admission requires a predecessor session"))?;
    }
    let (controller_keys, worker_keys) = match trust {
        TrustMode::Token => (None, None),
        TrustMode::Mac => {
            let token = RunToken::generate()?;
            let authority = JoinAuthority::new([1; 16], trust, token.clone(), descriptor)?;
            let challenge = authority.mac_challenge(&request)?;
            let (proof, worker_keys) = challenge.respond(&token, &request)?;
            let (_, controller_keys) =
                authority.authenticate_mac(request.clone(), &challenge, &proof)?;
            (Some(controller_keys), Some(worker_keys))
        }
    };
    let controller_prepared = if is_successor {
        controller_guard
            .prepare_replacement_for_test(
                request.member,
                request.session_id,
                worker_peer,
                controller_keys,
            )?
            .0
    } else {
        controller_guard.prepare(
            request.member,
            request.session_id,
            worker_peer,
            controller_keys,
        )?
    };
    let successor_base = if is_successor && grant.is_some() {
        Some(
            controller_guard
                .credit_command_sequence_for_probe(MemberId::WorkerGroup(group))
                .ok_or_else(|| anyhow::anyhow!("successor admission requires a sequence base"))?,
        )
    } else {
        None
    };
    if let Some(grant) = grant {
        controller_prepared.with_grant(grant.clone())?.commit();
    } else {
        controller_prepared.commit();
    }
    let worker_prepared = worker_guard.prepare(
        request.member,
        request.session_id,
        controller_peer,
        worker_keys,
    )?;
    let worker_prepared = if let Some(base) = successor_base {
        worker_prepared.with_credit_ingress_base_for_probe(base)?
    } else {
        worker_prepared
    };
    if let Some(grant) = grant {
        worker_prepared.with_grant(grant.clone())?.commit();
    } else {
        worker_prepared.commit();
    }
    Ok(worker_guard)
}
