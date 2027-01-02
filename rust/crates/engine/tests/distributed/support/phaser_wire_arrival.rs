// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real wire-arrival retries owned by phaser transport proof.

use aiperf_engine::distributed::admitted_session::AdmittedSessionGuard;
use aiperf_engine::distributed::join::mac::MacPurpose;
use aiperf_engine::distributed::phaser::{GateArrival, GateArrivalRejection, GateId};
use aiperf_engine::distributed::transport::connect::probe::RegistrationDeadline;
use aiperf_engine::distributed::transport::phaser_velo::HANDLER_PHASER_ARRIVE;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::{sync::Arc, time::Duration};
use velo::{PeerInfo, Velo};

/// Test-side wire declaration, with member identity supplied only by admission.
#[derive(Serialize, Deserialize)]
pub(crate) struct PhaserArriveRequest {
    pub(crate) gate: GateId,
}

/// Test-side decode of the controller's actual wire disposition.
#[derive(Serialize, Deserialize)]
pub(crate) enum PhaserArriveReply {
    Accepted(GateArrival),
    Rejected(GateArrivalRejection),
}

/// Arrive at one controller-opened planned-membership gate as this worker
/// group, retrying until the controller acknowledges under the caller's
/// non-resetting `deadline`. A delivered rejection (unplanned member, unknown
/// gate, excused member, finalized phaser) is an acknowledgement and fails
/// immediately without retry; only a missing reply retries. Server-side
/// accounting is idempotent, so a retried arrival never double counts.
///
/// Test-only: production's START arrival rides the worker-group RPC
/// preflight (the controller arrives in-process), so no production caller
/// drives this wire path — it exists to exercise the arrive handler.
pub(crate) async fn arrive(
    velo: &Arc<Velo>,
    controller: &PeerInfo,
    guard: &Arc<AdmittedSessionGuard>,
    gate: GateId,
    deadline: RegistrationDeadline,
) -> anyhow::Result<GateArrival> {
    velo.register_peer(controller.clone())
        .map_err(|error| anyhow::anyhow!("register_peer controller: {error}"))?;
    let mut backoff = Duration::from_millis(25);
    let mut last_error: Option<anyhow::Error> = None;
    loop {
        if deadline.is_elapsed() {
            break;
        }
        let attempt = async {
            let body = rmp_serde::to_vec(&PhaserArriveRequest { gate })
                .map_err(|error| anyhow::anyhow!("encode PhaserArriveRequest: {error}"))?;
            let reply_bytes = guard
                .submit_worker(
                    MacPurpose::PhaseSignal,
                    Bytes::from(body),
                    |peer, framed| {
                        let velo = velo.clone();
                        async move {
                            velo.unary(HANDLER_PHASER_ARRIVE)
                                .map_err(|error| anyhow::anyhow!("phaser arrive builder: {error}"))?
                                .raw_payload(framed)
                                .instance(peer.instance_id())
                                .send()
                                .await
                                .map_err(|error| anyhow::anyhow!("phaser arrive send: {error}"))
                        }
                    },
                )
                .await
                .map_err(|error| anyhow::anyhow!("phaser arrive admission: {error}"))??;
            let reply_bytes = guard
                .open_controller_response(MacPurpose::PhaserArrivalReply, controller, reply_bytes)
                .map_err(|error| anyhow::anyhow!("phaser arrive reply rejected: {error}"))?;
            let reply: PhaserArriveReply = rmp_serde::from_slice(&reply_bytes)
                .map_err(|error| anyhow::anyhow!("decode PhaserArriveReply: {error}"))?;
            Ok::<_, anyhow::Error>(reply)
        };
        match tokio::time::timeout_at(deadline.instant(), attempt).await {
            Ok(Ok(PhaserArriveReply::Accepted(arrival))) => return Ok(arrival),
            Ok(Ok(PhaserArriveReply::Rejected(rejection))) => {
                return Err(anyhow::Error::new(rejection));
            }
            Ok(Err(error)) => last_error = Some(error),
            Err(_) => break,
        }
        let remaining = deadline
            .instant()
            .saturating_duration_since(tokio::time::Instant::now());
        let sleep_for = backoff.min(remaining);
        if !sleep_for.is_zero() {
            tokio::time::sleep(sleep_for).await;
        }
        backoff = (backoff * 2).min(Duration::from_millis(400));
    }
    Err(last_error
        .unwrap_or_else(|| anyhow::anyhow!("phaser arrive deadline elapsed before any ack")))
}
