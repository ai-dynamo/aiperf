// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timing-free views of the real frozen admission and startup diagnostics.

use super::*;
use crate::distributed::transport::connect::probe::{ConnectedController, RegistrationDeadline};

/// The production START membership gate.
pub const START_GATE_ID: crate::distributed::phaser::GateId = super::START_GATE_ID;

/// An actual prepared controller authority, including its committed-member ledger.
pub struct Admission(pub(crate) Arc<super::ControllerAdmission>);
impl Admission {
    /// Prepare the real no-artifact/no-flow fixture authority with the supplied
    /// phaser and planned recorded-corpus digest.
    pub fn prepare(
        material: &PrivateBootstrapMaterial,
        global: &SecretFreeRun,
        partitions: Vec<SecretFreeRun>,
        guard: Arc<AdmittedSessionGuard>,
        phaser: crate::distributed::phaser::Phaser,
        recorded_corpus_digest: Option<
            aiperf_workloads::graph::recorded_agent::RecordedCorpusDigest,
        >,
    ) -> Result<Self, JoinRejection> {
        super::ControllerAdmission::prepare(
            material,
            global,
            partitions,
            guard,
            super::AdmissionResources {
                phaser,
                registrar: None,
                dataset_delivery: super::ControllerDatasetDelivery::Authored,
                streaming_capability: None,
                recorded_corpus_digest,
                credit_flows: None,
                registered: Arc::new(tokio::sync::Notify::new()),
                replaced_incarnations: ReplacedIncarnations::default(),
                phase_ordinal_bases: Default::default(),
                phase_draw_bases: Default::default(),
            },
        )
        .map(Self)
    }
    /// Install the production metadata, challenge and admission handlers.
    pub fn install(&self, velo: &Arc<Velo>) -> anyhow::Result<()> {
        self.0.install(velo)
    }
    /// Borrow the actual phaser rather than reconstructing membership state.
    pub fn phaser(&self) -> &crate::distributed::phaser::Phaser {
        self.0.phaser()
    }
    /// Observe the actual committed unique-member count.
    pub fn admitted_count(&self) -> usize {
        self.0.ledger.admitted_count()
    }
}

/// An actual admission startup recorder.
#[derive(Debug, Default)]
pub struct Startup(crate::distributed::startup::AdmissionStartup);

/// Values copied from the actual startup recorder, without synthesized timings.
#[derive(Debug)]
pub struct StartupObservation {
    /// Actual metadata stage duration.
    pub metadata_ns: Option<u64>,
    /// Actual challenge stage duration.
    pub challenge_ns: Option<u64>,
    /// Actual admission stage duration.
    pub admission_ns: Option<u64>,
    /// Actual restored-plan stage duration.
    pub restore_ns: Option<u64>,
    /// Actual total handler wait duration.
    pub handler_wait_ns: Option<u64>,
    /// Actual metadata readiness duration.
    pub metadata_handler_wait_ns: Option<u64>,
    /// Actual metadata refresh duration.
    pub metadata_refresh_ns: Option<u64>,
    /// Actual metadata refresh count.
    pub metadata_refresh_attempts: u64,
    /// Actual challenge readiness duration.
    pub challenge_handler_wait_ns: Option<u64>,
    /// Actual challenge refresh duration.
    pub challenge_refresh_ns: Option<u64>,
    /// Actual challenge refresh count.
    pub challenge_refresh_attempts: u64,
    /// Actual admission readiness duration.
    pub admission_handler_wait_ns: Option<u64>,
    /// Actual admission refresh duration.
    pub admission_refresh_ns: Option<u64>,
    /// Actual admission refresh count.
    pub admission_refresh_attempts: u64,
    /// Actual metadata attempt count.
    pub metadata_attempts: u64,
    /// Actual challenge attempt count.
    pub challenge_attempts: u64,
    /// Actual admission attempt count.
    pub admission_attempts: u64,
}
impl Startup {
    /// Observe all actual recorded stage fields.
    pub fn snapshot(&self) -> StartupObservation {
        let s = self.0;
        StartupObservation {
            metadata_ns: s.metadata_ns,
            challenge_ns: s.challenge_ns,
            admission_ns: s.admission_ns,
            restore_ns: s.restore_ns,
            handler_wait_ns: s.handler_wait_ns,
            metadata_handler_wait_ns: s.metadata_handler_wait_ns,
            metadata_refresh_ns: s.metadata_refresh_ns,
            metadata_refresh_attempts: s.metadata_refresh_attempts,
            challenge_handler_wait_ns: s.challenge_handler_wait_ns,
            challenge_refresh_ns: s.challenge_refresh_ns,
            challenge_refresh_attempts: s.challenge_refresh_attempts,
            admission_handler_wait_ns: s.admission_handler_wait_ns,
            admission_refresh_ns: s.admission_refresh_ns,
            admission_refresh_attempts: s.admission_refresh_attempts,
            metadata_attempts: s.metadata_attempts,
            challenge_attempts: s.challenge_attempts,
            admission_attempts: s.admission_attempts,
        }
    }
}

/// Actual dial and hello diagnostics from the answered connection.
pub struct ConnectionStartupObservation {
    /// Actual DNS/dial resolution duration.
    pub resolve_ns: Option<u64>,
    /// Actual initial hello duration.
    pub hello_ns: Option<u64>,
}
/// Copy the actual connection startup fields.
pub fn connection_startup(controller: &ConnectedController) -> ConnectionStartupObservation {
    ConnectionStartupObservation {
        resolve_ns: controller.0.startup.resolve_ns,
        hello_ns: controller.0.startup.hello_ns,
    }
}

/// Actual restored public admission evidence and replay identity.
pub struct Restored {
    /// The restored executable run.
    pub run: aiperf_core::config::model::BenchmarkRun,
    /// The actual admitted session reply.
    pub admission: JoinReply,
    /// The controller's planned recorded-corpus digest, as admitted.
    pub recorded_corpus_digest:
        Option<aiperf_workloads::graph::recorded_agent::RecordedCorpusDigest>,
    /// The actual independently restored redaction inventory.
    pub secret_values: aiperf_core::model::exchange::redact::SecretValues,
}
/// Join through the actual bounded metadata, challenge and admission path.
pub async fn join_worker(
    velo: &Arc<Velo>,
    controller: &ConnectedController,
    material: &PrivateBootstrapMaterial,
    guard: &Arc<AdmittedSessionGuard>,
    artifact_digest: Option<[u8; 32]>,
    deadline: RegistrationDeadline,
    startup: &mut Startup,
) -> anyhow::Result<Restored> {
    let restored = super::join_worker(
        velo,
        &controller.0,
        material,
        guard,
        artifact_digest,
        deadline.0,
        &mut startup.0,
    )
    .await?;
    Ok(Restored {
        run: restored.run,
        admission: restored.header.admission,
        recorded_corpus_digest: restored.header.recorded_corpus_digest,
        secret_values: restored.secret_values,
    })
}
