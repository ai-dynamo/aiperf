// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Serving a hub retains plugin-owned control-plane lifetimes.

use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

struct LifetimePlugin(Arc<AtomicBool>);

impl Drop for LifetimePlugin {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

impl HubPlugin for LifetimePlugin {
    fn prefix(&self) -> &str {
        "/lifetime"
    }
    fn router(&self) -> axum::Router {
        axum::Router::new()
    }
    fn register_velo_handlers(&self, _: &Arc<Velo>) -> Result<(), HubError> {
        Ok(())
    }
}

struct DrainPlugin {
    tracked: bool,
    pending: bool,
}

impl HubPlugin for DrainPlugin {
    fn prefix(&self) -> &str {
        "/drain"
    }
    fn router(&self) -> axum::Router {
        axum::Router::new()
    }
    fn register_velo_handlers(&self, _: &Arc<Velo>) -> Result<(), HubError> {
        Ok(())
    }
    fn has_terminal_pumps(&self) -> bool {
        self.tracked
    }
    fn has_pending_terminal_pumps(&self) -> bool {
        self.pending
    }
}

#[tokio::test(start_paused = true)]
async fn terminal_drain_skips_idle_and_bounds_pending_or_recovery_waits() {
    use crate::distributed::transport::connect::{BindSpec, build_velo};
    for (tracked, pending, recover, elapsed_ms) in [
        (false, false, true, 0),
        (true, false, false, 0),
        (true, false, true, 550),
        (true, true, true, 1000),
    ] {
        let mut hub = Hub::new(build_velo(BindSpec::TcpLoopback).await.unwrap());
        hub.register(Box::new(DrainPlugin { tracked, pending }))
            .unwrap();
        let server = hub.serve("127.0.0.1:0".parse().unwrap()).await.unwrap();
        let timeline = crate::distributed::paused_clock::PausedClock::new();
        let start = timeline.epoch();
        server.drain_terminal_pushes(start, recover).await;
        assert_eq!(
            start.elapsed(),
            std::time::Duration::from_millis(elapsed_ms)
        );
        server.shutdown().await;
    }
}

#[tokio::test]
async fn plugin_lifetime_extends_through_serving_until_shutdown() {
    use crate::distributed::transport::connect::{BindSpec, build_velo};
    let dropped = Arc::new(AtomicBool::new(false));
    let velo = build_velo(BindSpec::TcpLoopback).await.unwrap();
    let mut hub = Hub::new(velo);
    hub.register(Box::new(LifetimePlugin(dropped.clone())))
        .unwrap();
    let server = hub.serve("127.0.0.1:0".parse().unwrap()).await.unwrap();
    assert!(!dropped.load(Ordering::SeqCst));
    server.shutdown().await;
    assert!(dropped.load(Ordering::SeqCst));
}
