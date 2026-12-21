// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native suite quiescence before protected result and independent release cuts.

use std::future::Future;
use std::path::Path;
use std::sync::Arc;

use crate::kube::deployment::contracts::{
    deployment::EvalBootstrap,
    receipt::{ResultDisposition, WriterIdentity},
};
use aiperf_core::clock::Clock;
use aiperf_eval::kubernetes::KubernetesRunCustody;
use aiperf_eval::runs::scheduler::{
    EvalRunOutcome, RunDirLock,
    admission::{EvalRunAdmission, EvalRunAdmissionState},
};
use std::rc::Rc;

use crate::kube::deployment::engine::EngineError;
use crate::kube::deployment::pause::PauseReader;
use crate::kube::deployment::seals::{
    DurableRelease, DurableResult, ResultCut, seal_release, seal_result,
};

/// Exact admitted controller context retained independently of the suite future.
/// The PID1 supervisor retains current writer authority over this whole engine.
pub struct ControllerRun<'a> {
    /// Existing suite root inside this admitted writer's protected epoch.
    pub root: &'a Path,
    /// Exact original role bootstrap.
    pub bootstrap: &'a EvalBootstrap,
    /// Downward-API-bound controller Pod UID and admitted epoch.
    pub writer: WriterIdentity,
    /// The same run custody retained before acquisition and by every suite worker.
    pub custody: Arc<KubernetesRunCustody>,
    /// Actual exclusive root ownership and durable suite admission, not progress.
    pub admission: Arc<EvalRunAdmission>,
    /// Injected clock for provider initialization and reconciliation.
    pub clock: Rc<dyn Clock>,
    /// The same inherited pause ledger supplied to every worker allowance.
    pub pauses: Arc<PauseReader>,
}

/// Durable terminal evidence; a pending release remains explicit and recoverable.
pub struct SealedControllerRun {
    /// Original suite exit semantics, independent of result/release receipt presence.
    pub exit_code: i32,
    /// Frozen report and coverage only after durable suite admission.
    pub result: Option<DurableResult>,
    /// Present only when all exact create/resource custody is qualified released.
    pub release: Option<DurableRelease>,
}

impl ControllerRun<'_> {
    /// Own acquisition, preparation and execution through cancellation, then drop
    /// the whole future before observing custody. Pool drop joins trusted workers,
    /// settling model/capture and environment backstops without synthetic terminals.
    pub async fn drive(
        self,
        suite: impl Future<Output = Result<EvalRunOutcome, EngineError>>,
        cancellation: impl Future<Output = ()>,
    ) -> Result<SealedControllerRun, EngineError> {
        let (disposition, exit_code) = {
            let mut suite = Box::pin(suite);
            tokio::select! {
                biased;
                () = cancellation => (ResultDisposition::Cancelled, 0),
                result = &mut suite => match result {
                    Ok(_) => (ResultDisposition::Completed, 0),
                    Err(_) => (ResultDisposition::Failed, 1),
                },
            }
            // The owned future (and its WorkerPool) drops at this scope boundary,
            // not after snapshot/sealing. Dropping a pinned reference is insufficient.
        };
        let admission = self.admission.state().map_err(|_| EngineError::Terminal)?;
        match admission {
            EvalRunAdmissionState::Opening => return Err(EngineError::Terminal),
            EvalRunAdmissionState::BeforeEvalRun => {
                self.admission
                    .prepare_before_eval_run_root()
                    .map_err(|_| EngineError::Terminal)?;
                let directory = self
                    .admission
                    .directory()
                    .map_err(|_| EngineError::Terminal)?;
                self.custody
                    .initialize_run(&directory, self.admission.root_label(), &self.clock)
                    .await
                    .map_err(|_| EngineError::Terminal)?;
            }
            EvalRunAdmissionState::Admitted => {}
        }
        let custody = self
            .custody
            .snapshot()
            .await
            .map_err(|_| EngineError::Terminal)?;
        let fully_released = custody
            .is_fully_released()
            .map_err(|_| EngineError::Terminal)?;
        // Snapshot performs awaited exact namespace validation; only now acquire
        // the suite guard, so neither execution nor this API await holds it.
        let lock = RunDirLock::acquire(self.root).map_err(|_| EngineError::Terminal)?;
        let result = if admission == EvalRunAdmissionState::Admitted {
            Some(
                seal_result(
                    &lock,
                    ResultCut {
                        bootstrap: self.bootstrap,
                        writer: &self.writer,
                        custody: custody.clone(),
                        pauses: &self.pauses,
                        disposition,
                    },
                )
                .map_err(|_| EngineError::Terminal)?,
            )
        } else {
            None
        };
        let release = if fully_released {
            Some(
                seal_release(&lock, self.bootstrap, &self.writer, custody)
                    .map_err(|_| EngineError::Terminal)?,
            )
        } else {
            None
        };
        Ok(SealedControllerRun {
            exit_code,
            result,
            release,
        })
    }
}
