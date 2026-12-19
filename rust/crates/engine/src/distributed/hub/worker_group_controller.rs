// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-group admission and control handlers on the run's sole Velo host.
//!
//! The prepared admission authority freezes membership and secret-free partitions
//! before this plugin installs its metadata, join and application handlers through
//! [`VeloControllerTransport::bind_controller`]. The HTTP surface is diagnostic
//! only: `GET {prefix}/status` reports fixed worker count and plugin identity;
//! it never admits peers or returns executable envelopes.
//!
//! Because [`VeloControllerTransport`] carries a live [`ControllerTransport::recv`]
//! stream the controller must own after registration, the plugin captures the bound
//! transport into a shared slot at [`register_velo_handlers`](HubPlugin::register_velo_handlers)
//! time; the bootstrap holds a clone of that slot (via [`transport_slot`](WorkerGroupControllerHubPlugin::transport_slot))
//! and [`take`](std::sync::Mutex)s the transport back out once `Hub::register` returns.

use std::sync::{Arc, Mutex};

use axum::Json;
use axum::extract::State;
use axum::routing::get;
use serde_json::json;
use velo::Velo;

use super::plugin::{HubAbiRequirement, HubError, HubPlugin};
use crate::distributed::run_admission::ControllerAdmission;
use crate::distributed::transport::velo_transport::VeloControllerTransport;

/// The default HTTP mount point / diagnostic identity for the worker-group↔controller plugin.
pub const DISTRIBUTED_CONTROLLER_PREFIX: &str = "/worker-group";

/// A shared, take-once slot for the [`VeloControllerTransport`] the plugin binds at
/// registration. The bootstrap holds a clone and takes the transport out after the
/// hub has installed the plugin's velo handlers.
pub type TransportSlot = Arc<Mutex<Option<VeloControllerTransport>>>;

/// Immutable facts the diagnostic HTTP surface reports.
#[derive(Clone, Debug)]
struct WorkerGroupStatus {
    prefix: String,
    worker_group_count: u32,
}

/// The worker-group↔controller hub plugin. Registers the six control-plane velo handlers on
/// the shared hub velo instance and captures the resulting transport for the
/// bootstrap to own.
pub struct WorkerGroupControllerHubPlugin {
    prefix: String,
    admission: Arc<ControllerAdmission>,
    transport: TransportSlot,
}

impl WorkerGroupControllerHubPlugin {
    /// Mount the frozen admission authority at the default diagnostic prefix.
    pub(crate) fn new(admission: Arc<ControllerAdmission>) -> Self {
        Self {
            prefix: DISTRIBUTED_CONTROLLER_PREFIX.to_owned(),
            admission,
            transport: Arc::new(Mutex::new(None)),
        }
    }

    /// A clone of the take-once slot the bound [`VeloControllerTransport`] lands in.
    /// The bootstrap clones this BEFORE boxing the plugin into `Hub::register`, then
    /// [`Option::take`]s the transport out once registration has installed the velo
    /// handlers.
    pub fn transport_slot(&self) -> TransportSlot {
        self.transport.clone()
    }
}

/// `GET {prefix}/status` — the diagnostic HTTP surface: the anchor's fixed facts.
async fn http_status(State(status): State<Arc<WorkerGroupStatus>>) -> Json<serde_json::Value> {
    Json(json!({
        "plugin": status.prefix,
        "worker_group_count": status.worker_group_count,
        "role": "worker-group-controller-anchor",
    }))
}

impl HubPlugin for WorkerGroupControllerHubPlugin {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn required_abi(&self) -> HubAbiRequirement {
        HubAbiRequirement::current()
    }

    fn router(&self) -> axum::Router {
        let status = Arc::new(WorkerGroupStatus {
            prefix: self.prefix.clone(),
            worker_group_count: self.admission.planned_count(),
        });
        axum::Router::new()
            .route("/status", get(http_status))
            .with_state(status)
    }

    fn register_velo_handlers(&self, velo: &Arc<Velo>) -> Result<(), HubError> {
        // Bind the exact control-plane handlers onto the shared hub velo instance and
        // capture the transport so the bootstrap can own its `recv` stream.
        // Claim the slot before installing any handler: a poisoned slot then
        // refuses registration while the shared velo carries none of this
        // plugin's handlers.
        let mut slot = self.transport.lock().map_err(|_| HubError::PoisonedState {
            prefix: self.prefix.clone(),
            state: "worker-group controller transport slot",
        })?;
        let transport =
            VeloControllerTransport::bind_controller(velo.clone(), Arc::clone(&self.admission))
                .map_err(|error| HubError::VeloHandler {
                    prefix: self.prefix.clone(),
                    message: error.to_string(),
                })?;
        *slot = Some(transport);
        Ok(())
    }
}

#[cfg(feature = "test-util")]
impl WorkerGroupControllerHubPlugin {
    /// Mount the actual integration-prepared admission authority.
    pub fn new_for_probe(admission: crate::distributed::admission_probe::Admission) -> Self {
        Self::new(admission.0)
    }
}
