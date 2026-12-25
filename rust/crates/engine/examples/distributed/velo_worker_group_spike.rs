// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Discovery-free Velo peer registration between two local instances.
//!
//! The worker group registers the controller's `PeerInfo` and sends its own `PeerInfo`
//! through the typed registration handler so replies can route back.
//!
//! Run: `cargo run -p aiperf-engine --features distributed --example distributed_velo_worker_group_spike`

use std::sync::Arc;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use velo::transports::tcp::TcpTransportBuilder;
use velo::{Handler, TypedContext, Velo};

/// The worker group's registration payload: its `worker_group_id` plus its own serialized
/// `PeerInfo` (rmp) so the controller can `register_peer` and reach it back.
#[derive(Serialize, Deserialize, Clone)]
struct Register {
    worker_group_id: u32,
    worker_group_peer: Vec<u8>,
}

/// Stand-in for the `WorkerGroupLaunchSpec` reply.
#[derive(Serialize, Deserialize, Clone, Debug)]
struct SpecReply {
    worker_group_id: u32,
    ok: bool,
}

async fn build_tcp_velo() -> Result<Arc<Velo>> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").context("bind loopback")?;
    let transport = Arc::new(
        TcpTransportBuilder::new()
            .from_listener(listener)
            .context("from_listener")?
            .build()
            .context("tcp build")?,
    );
    Velo::builder()
        .add_transport(transport)
        .build()
        .await
        .context("velo build")
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> Result<()> {
    let controller = build_tcp_velo().await?;
    controller
        .register_handler(
            Handler::typed_unary_async(
                "aiperf.distributed.worker_group.register",
                |ctx: TypedContext<Register>| async move {
                    // Register the advertised worker group identity before replying.
                    let peer: velo::PeerInfo = rmp_serde::from_slice(&ctx.input.worker_group_peer)
                        .context("decode worker group PeerInfo")?;
                    ctx.msg
                        .register_peer(peer)
                        .context("register_peer worker group")?;
                    Ok(SpecReply {
                        worker_group_id: ctx.input.worker_group_id,
                        ok: true,
                    })
                },
            )
            .build(),
        )
        .context("register handler")?;

    let controller_peer_bytes =
        rmp_serde::to_vec(&controller.peer_info()).context("encode controller PeerInfo")?;

    let worker_group = build_tcp_velo().await?;
    let controller_peer: velo::PeerInfo =
        rmp_serde::from_slice(&controller_peer_bytes).context("decode controller PeerInfo")?;
    worker_group
        .register_peer(controller_peer.clone())
        .context("register_peer controller")?;

    let reply: SpecReply = worker_group
        .typed_unary::<SpecReply>("aiperf.distributed.worker_group.register")
        .context("build typed_unary")?
        .payload(&Register {
            worker_group_id: 7,
            worker_group_peer: rmp_serde::to_vec(&worker_group.peer_info())
                .context("encode worker group PeerInfo")?,
        })
        .context("attach payload")?
        .instance(controller_peer.instance_id())
        .send()
        .await
        .context("register send")?;

    assert!(
        reply.ok && reply.worker_group_id == 7,
        "unexpected reply: {reply:?}"
    );
    println!("registration reply: {reply:?}");
    Ok(())
}
