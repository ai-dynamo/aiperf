// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One admitted, run-owned rendezvous for actual autonomous issuer widths.

use aiperf_core::model::distributed::marker_frontier::{
    MarkerPhaseBudget, ResolvedMarkerFloors, common_marker_floors,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::distributed::join::mac::MacPurpose;

/// Actual autonomous-width declaration carried by the authenticated rendezvous.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarkerFloorDeclaration {
    /// Run identity whose marker plan admits this declaration.
    pub benchmark_id: String,
    /// Committed worker-group identity.
    pub worker_group_id: u32,
    /// Actual worker width reported by this group.
    pub worker_slots: u32,
}

/// Controller disposition of an authenticated autonomous-width declaration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MarkerFloorStatus {
    /// Other admitted groups have not declared their widths.
    Pending,
    /// Every admitted width established the common plan.
    Resolved(ResolvedMarkerFloors),
    /// The declaration conflicts with the admitted plan.
    Rejected,
    /// The run has stopped the rendezvous.
    Stopped,
}

/// Authenticated receipt bound to the exact declaration bytes.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarkerFloorReceipt {
    /// Digest of the declaration this receipt answers.
    pub declaration: [u8; 32],
    /// Actual controller disposition for that declaration.
    pub status: MarkerFloorStatus,
}

struct Plan {
    benchmark_id: String,
    phases: Vec<MarkerPhaseBudget>,
    widths: Vec<Option<u32>>,
    resolution: Option<Result<ResolvedMarkerFloors, ()>>,
}

#[derive(Default)]
struct State {
    plan: Option<Plan>,
    stopped: bool,
}

#[derive(Default)]
pub(crate) struct MarkerFloorRendezvous(Mutex<State>);

impl MarkerFloorRendezvous {
    pub(crate) fn configure(
        &self,
        benchmark_id: &str,
        phases: Vec<MarkerPhaseBudget>,
        groups: u32,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(groups > 0, "marker floor plan has no worker groups");
        anyhow::ensure!(
            phases
                .iter()
                .all(|phase| phase.requests.is_some() || phase.sessions.is_some()),
            "autonomous marker plan has an unbounded phase"
        );
        // MessagePack's widest integers and array headers, plus receipt/enum framing.
        // Bound the inventory before allocating slots, including in token mode.
        let reply_bound = phases
            .len()
            .checked_add(1)
            .and_then(|n| n.checked_mul(9))
            .and_then(|n| {
                (groups as usize)
                    .checked_mul(5)
                    .and_then(|m| n.checked_add(m))
            })
            .and_then(|n| n.checked_add(128))
            .ok_or_else(|| anyhow::anyhow!("marker floor inventory size overflow"))?;
        anyhow::ensure!(
            reply_bound <= MacPurpose::MarkerFloorReply.max_payload_bytes(),
            "marker floor inventory exceeds the admitted reply budget"
        );
        let request = MarkerFloorDeclaration {
            benchmark_id: benchmark_id.to_owned(),
            worker_group_id: groups - 1,
            worker_slots: u32::MAX,
        };
        anyhow::ensure!(
            rmp_serde::to_vec(&request)?.len()
                <= MacPurpose::MarkerFloorRequest.max_payload_bytes(),
            "marker floor declaration exceeds the admitted request budget"
        );
        let mut state = self.0.lock();
        anyhow::ensure!(
            !state.stopped && state.plan.is_none(),
            "marker floor plan already configured or stopped"
        );
        state.plan = Some(Plan {
            benchmark_id: benchmark_id.to_owned(),
            phases,
            widths: vec![None; groups as usize],
            resolution: None,
        });
        Ok(())
    }

    pub(crate) fn declare(&self, declaration: &MarkerFloorDeclaration) -> MarkerFloorStatus {
        let mut state = self.0.lock();
        if state.stopped {
            return MarkerFloorStatus::Stopped;
        }
        let Some(plan) = state.plan.as_mut() else {
            return MarkerFloorStatus::Rejected;
        };
        if declaration.benchmark_id != plan.benchmark_id || declaration.worker_slots == 0 {
            return MarkerFloorStatus::Rejected;
        }
        let Some(slot) = plan.widths.get_mut(declaration.worker_group_id as usize) else {
            return MarkerFloorStatus::Rejected;
        };
        if slot.is_some_and(|width| width != declaration.worker_slots) {
            return MarkerFloorStatus::Rejected;
        }
        *slot = Some(declaration.worker_slots);
        if plan.resolution.is_none() {
            if let Some(widths) = plan.widths.iter().copied().collect::<Option<Vec<_>>>() {
                plan.resolution = Some(
                    common_marker_floors(&plan.phases, &widths)
                        .map(|floors| ResolvedMarkerFloors { widths, floors })
                        .map_err(|_| ()),
                );
            } else {
                return MarkerFloorStatus::Pending;
            }
        }
        match &plan.resolution {
            Some(Ok(resolved)) => MarkerFloorStatus::Resolved(resolved.clone()),
            _ => MarkerFloorStatus::Rejected,
        }
    }

    pub(crate) fn stop(&self) {
        self.0.lock().stopped = true;
    }
}

pub(super) fn register(
    velo: &velo::Velo,
    guard: std::sync::Arc<crate::distributed::admitted_session::AdmittedSessionGuard>,
    service: std::sync::Arc<MarkerFloorRendezvous>,
) -> anyhow::Result<()> {
    use crate::distributed::join::MemberId;
    velo.register_handler(
        velo::Handler::unary_handler_async(
            super::HANDLER_MARKER_FLOORS,
            move |ctx: velo::Context| {
                let guard = guard.clone();
                let service = service.clone();
                async move {
                    let opened = guard
                        .open_worker(MacPurpose::MarkerFloorRequest, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    anyhow::ensure!(
                        opened.payload.len() <= MacPurpose::MarkerFloorRequest.max_payload_bytes(),
                        "AdmissionRejected"
                    );
                    let declaration: MarkerFloorDeclaration =
                        rmp_serde::from_slice(&opened.payload)
                            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    anyhow::ensure!(
                        opened.member == MemberId::WorkerGroup(declaration.worker_group_id),
                        "AdmissionRejected"
                    );
                    let receipt = MarkerFloorReceipt {
                        declaration: *blake3::hash(&opened.payload).as_bytes(),
                        status: service.declare(&declaration),
                    };
                    let body = bytes::Bytes::from(rmp_serde::to_vec(&receipt)?);
                    anyhow::ensure!(
                        body.len() <= MacPurpose::MarkerFloorReply.max_payload_bytes(),
                        "AdmissionRejected"
                    );
                    let reply = guard
                        .submit_controller(
                            opened.member,
                            MacPurpose::MarkerFloorReply,
                            body,
                            |_, wire| async move { wire },
                        )
                        .await
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    Ok(Some(reply))
                }
            },
        )
        .build(),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn declaration(group: u32, width: u32) -> MarkerFloorDeclaration {
        MarkerFloorDeclaration {
            benchmark_id: "cache-probe".into(),
            worker_group_id: group,
            worker_slots: width,
        }
    }
    fn service() -> MarkerFloorRendezvous {
        let service = MarkerFloorRendezvous::default();
        service
            .configure(
                "cache-probe",
                vec![MarkerPhaseBudget {
                    requests: None,
                    sessions: Some(2),
                }],
                2,
            )
            .unwrap();
        service
    }

    #[test]
    fn widths_freeze_and_all_members_receive_one_immutable_resolution() {
        let service = service();
        assert_eq!(
            service.declare(&declaration(0, 3)),
            MarkerFloorStatus::Pending
        );
        assert_eq!(
            service.declare(&declaration(0, 3)),
            MarkerFloorStatus::Pending
        );
        assert_eq!(
            service.declare(&declaration(0, 2)),
            MarkerFloorStatus::Rejected
        );
        let resolved = MarkerFloorStatus::Resolved(ResolvedMarkerFloors {
            widths: vec![3, 1],
            floors: vec![0, 7],
        });
        assert_eq!(service.declare(&declaration(1, 1)), resolved);
        assert_eq!(service.declare(&declaration(0, 3)), resolved);
        assert_eq!(
            service.declare(&declaration(1, 2)),
            MarkerFloorStatus::Rejected
        );
        assert_eq!(service.declare(&declaration(1, 1)), resolved);
    }

    #[test]
    fn arrival_order_does_not_change_the_width_vector() {
        let service = service();
        assert_eq!(
            service.declare(&declaration(1, 3)),
            MarkerFloorStatus::Pending
        );
        assert_eq!(
            service.declare(&declaration(0, 1)),
            MarkerFloorStatus::Resolved(ResolvedMarkerFloors {
                widths: vec![1, 3],
                floors: vec![0, 8]
            })
        );
    }

    #[test]
    fn foreign_zero_and_wrong_benchmark_declarations_do_not_occupy_slots() {
        let service = service();
        assert_eq!(
            service.declare(&declaration(2, 1)),
            MarkerFloorStatus::Rejected
        );
        assert_eq!(
            service.declare(&declaration(0, 0)),
            MarkerFloorStatus::Rejected
        );
        let mut foreign = declaration(0, 1);
        foreign.benchmark_id = "other".into();
        assert_eq!(service.declare(&foreign), MarkerFloorStatus::Rejected);
        assert_eq!(
            service.declare(&declaration(1, 1)),
            MarkerFloorStatus::Pending
        );
        assert!(matches!(
            service.declare(&declaration(0, 1)),
            MarkerFloorStatus::Resolved(_)
        ));
    }

    #[test]
    fn arithmetic_failure_and_teardown_are_sticky() {
        let service = MarkerFloorRendezvous::default();
        service
            .configure(
                "cache-probe",
                vec![MarkerPhaseBudget {
                    requests: Some(u64::MAX),
                    sessions: None,
                }],
                1,
            )
            .unwrap();
        assert_eq!(
            service.declare(&declaration(0, 1)),
            MarkerFloorStatus::Rejected
        );
        assert_eq!(
            service.declare(&declaration(0, 1)),
            MarkerFloorStatus::Rejected
        );
        service.stop();
        assert_eq!(
            service.declare(&declaration(0, 1)),
            MarkerFloorStatus::Stopped
        );
        assert!(service.configure("cache-probe", vec![], 1).is_err());
    }

    #[test]
    fn configuration_requires_bounded_original_authority() {
        let service = MarkerFloorRendezvous::default();
        assert_eq!(
            service.declare(&declaration(0, 1)),
            MarkerFloorStatus::Rejected
        );
        assert!(service.configure("cache-probe", vec![], 0).is_err());
        assert!(
            service
                .configure(
                    "cache-probe",
                    vec![MarkerPhaseBudget {
                        requests: None,
                        sessions: None
                    }],
                    1
                )
                .is_err()
        );
        assert!(service.configure("cache-probe", vec![], u32::MAX).is_err());
        service.configure("cache-probe", vec![], 1).unwrap();
        assert!(service.configure("cache-probe", vec![], 1).is_err());
    }
}
