// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `/phaser` hub plugin: folds the velo monotonic-phaser control plane
//! ([`PhaserServer`]) onto the shared hub velo instance, so worker groups subscribe to the
//! controller's phaser broadcast over the one hub anchor instead of a plane bound
//! directly on the control-plane velo.
//!
//! The plugin reuses the phaser distribution verbatim — its
//! [`register_velo_handlers`](HubPlugin::register_velo_handlers) installs exactly the
//! `aiperf.phaser.subscribe` / `aiperf.phaser.event` / `aiperf.phaser.snapshot` /
//! `aiperf.phaser.arrive` handlers via [`PhaserServer::bind`], serving the same
//! [`Phaser`] the bootstrap `advance`s; only the mount point moves onto the hub.
//! The running [`HubServer`](super::HubServer) retains this plugin and its bound
//! [`PhaserServer`] so per-worker-group pumps remain owned through serving and
//! are aborted when the hub shuts down.
//!
//! The HTTP surface is a **dual-surface diagnostic**: `GET {prefix}/status` reports the
//! plane's handler names plus the phaser's live `current_generation`, so the same phaser
//! state the velo subscribe handler replays is observable over HTTP from the same plugin.

use std::sync::{Arc, Mutex};

use axum::Json;
use axum::extract::State;
use axum::routing::get;
use serde_json::json;
use velo::Velo;

use super::plugin::{HubAbiRequirement, HubError, HubPlugin};
use crate::distributed::admitted_session::AdmittedSessionGuard;
use crate::distributed::phaser::Phaser;
use crate::distributed::transport::phaser_velo::{
    HANDLER_PHASER_ARRIVE, HANDLER_PHASER_EVENT, HANDLER_PHASER_SNAPSHOT, HANDLER_PHASER_SUBSCRIBE,
    PhaserServer,
};

/// The default HTTP mount point / diagnostic identity for the phaser plugin.
pub const PHASER_PREFIX: &str = "/phaser";

/// The `/phaser` hub plugin. Registers the phaser control-plane velo handlers on the
/// shared hub velo instance, serving the bootstrap's [`Phaser`].
pub struct PhaserHubPlugin {
    prefix: String,
    phaser: Phaser,
    guard: Arc<AdmittedSessionGuard>,
    /// Owns the per-worker-group pumps until the running hub drops this plugin.
    server: Mutex<Option<PhaserServer>>,
}

impl PhaserHubPlugin {
    /// Construct the actual plugin for an authored admitted integration fixture.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn new_for_probe(phaser: Phaser, guard: Arc<AdmittedSessionGuard>) -> Self {
        Self::new(phaser, guard)
    }

    /// Build the plugin over the controller's [`Phaser`] (the same instance the bootstrap
    /// `advance`s), admitting callers from the controller's committed-roster guard.
    /// Uses the default [`PHASER_PREFIX`].
    pub(crate) fn new(phaser: Phaser, guard: Arc<AdmittedSessionGuard>) -> Self {
        Self {
            prefix: PHASER_PREFIX.to_owned(),
            phaser,
            guard,
            server: Mutex::new(None),
        }
    }
}

/// The immutable + live facts the diagnostic HTTP surface reports.
#[derive(Clone)]
struct PhaserStatus {
    prefix: String,
    phaser: Phaser,
}

/// `GET {prefix}/status` — the dual-surface diagnostic: the control-plane handler names
/// plus the phaser's live generation (the same state the velo subscribe handler replays),
/// and the planned-membership gate observability (opened gates, excused members).
async fn http_status(State(status): State<Arc<PhaserStatus>>) -> Json<serde_json::Value> {
    Json(json!({
        "plugin": status.prefix,
        "generation": status.phaser.current_generation(),
        "subscribe_handler": HANDLER_PHASER_SUBSCRIBE,
        "event_handler": HANDLER_PHASER_EVENT,
        "snapshot_handler": HANDLER_PHASER_SNAPSHOT,
        "arrive_handler": HANDLER_PHASER_ARRIVE,
        "planned_members": status.phaser.planned_membership(),
        "gates": status.phaser.gate_count(),
        "excused_members": status.phaser.excused_members().len(),
    }))
}

impl HubPlugin for PhaserHubPlugin {
    fn has_terminal_pumps(&self) -> bool {
        self.server
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .is_some_and(|server| server.tracked_pump_count() > 0)
    }

    fn has_pending_terminal_pumps(&self) -> bool {
        self.server
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .is_some_and(PhaserServer::has_pending_pumps)
    }

    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn required_abi(&self) -> HubAbiRequirement {
        HubAbiRequirement::current()
    }

    fn router(&self) -> axum::Router {
        let status = Arc::new(PhaserStatus {
            prefix: self.prefix.clone(),
            phaser: self.phaser.clone(),
        });
        axum::Router::new()
            .route("/status", get(http_status))
            .with_state(status)
    }

    fn register_velo_handlers(&self, velo: &Arc<Velo>) -> Result<(), HubError> {
        // Claim the slot before installing any handler: a poisoned slot then
        // refuses registration while the shared velo carries none of this
        // plugin's handlers.
        let mut slot = self.server.lock().map_err(|_| HubError::PoisonedState {
            prefix: self.prefix.clone(),
            state: "phaser server slot",
        })?;
        let server = PhaserServer::bind(velo.clone(), self.phaser.clone(), self.guard.clone())
            .map_err(|error| HubError::VeloHandler {
                prefix: self.prefix.clone(),
                message: error.to_string(),
            })?;
        *slot = Some(server);
        Ok(())
    }
}
