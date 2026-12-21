// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reusable construction of one execution pipeline's record capture and the
//! turn dispatcher bound to it.
//!
//! The single-thread coordinator ([`super::compose_sidecars`]) and each
//! thread-per-core shard ([`super::sharding`]) share one sequence: decide the
//! retention mode, open the streaming per-record artifact lane on the exact-fold
//! path, build a [`RunCapture`], and wrap it in a [`ConfiguredDispatcher`]. The
//! two callers differ only in inputs, so the sequence is one function over a
//! request value. Native writers are constructed at this pre-traffic boundary
//! and transferred synchronously to the run-owned output worker; retained
//! batches stay with their own owner.

pub mod error_order;
pub mod processors;
pub mod reports;
#[cfg(test)]
pub mod test_executor;

pub use reports::CaptureReportPump;

use crate::capture::execute::prefix_cache::PrefixCacheLookup;
use crate::kernel::output_worker::RecordLanePaths;
use crate::kernel::shutdown::finish_with_shutdown;
use aiperf_core::model::distributed::IssuanceAuthority;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::model::metrics::RecordIngest;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::request_execution::dispatch::RequestExecutor;
use aiperf_results::metrics::MetricsAccumulator;
use anyhow::{Result, anyhow, ensure};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
    sync::Arc,
};
use uuid::Uuid;
use {
    crate::capture::accuracy::AccuracyRecordProcessor,
    crate::capture::accuracy::ProblemAssociation,
    crate::capture::execute::capture::ConfiguredDispatcher,
    crate::capture::execute::capture::RunCapture,
};
use {
    aiperf_core::clock::Clock, aiperf_core::clock::RealClock, aiperf_core::clock::RealClockAnchor,
};

/// The retention decisions a run makes before it dispatches anything.
///
/// Named fields rather than adjacent positional `bool` arguments, so a
/// transposed flag cannot survive silently at a call site, and a pipeline
/// assembler threads one value instead of several.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RunCapturePolicy {
    /// Whether verbatim raw HTTP exchanges are retained for `raw.jsonl`.
    pub is_raw_enabled: bool,
    /// Whether a live-results sink or heartbeat lane consumes each record.
    pub needs_live_record: bool,
    /// Whether an adaptive phase consumes each completed turn's record.
    pub needs_adaptive_record: bool,
    /// Whether the run requested exact-fold retention. Sketch storage wins over
    /// this flag; see `RunCapturePolicy::capture_mode`.
    pub is_exact_fold: bool,
    /// Whether classified context overflows take the skip path.
    pub drops_agentic_overflow_records: bool,
}

/// The three mutually exclusive record-retention paths.
///
/// This enumerates the paths [`RunCapture`] implements. `Retained` keeps every
/// record for the batch writers, `ExactFold` folds each record into an exact
/// accumulator and drops it mid-run, and `Sketch` folds into a bounded t-digest.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CaptureMode {
    /// Retain every completed record until finalization.
    Retained,
    /// Fold into an exact accumulator and drop the record mid-run.
    ExactFold,
    /// Fold into a bounded t-digest and drop the record mid-run.
    Sketch,
}

impl RunCapturePolicy {
    /// Resolve the retention path this policy selects under a storage mode.
    ///
    /// Sketch storage takes precedence, because sketch keeps a bounded t-digest
    /// and exact-fold keeps exact NaN-sparse columns and the two cannot both
    /// hold. `RunCapture` already applies that same coercion internally; this
    /// function makes it nameable so the lane and OTLP gates can be derived from
    /// the same decision the capture makes.
    pub fn capture_mode(
        self,
        storage: &aiperf_core::model::metrics::MetricsStorageMode,
    ) -> CaptureMode {
        match storage {
            aiperf_core::model::metrics::MetricsStorageMode::Sketch { .. } => CaptureMode::Sketch,
            aiperf_core::model::metrics::MetricsStorageMode::Exact if self.is_exact_fold => {
                CaptureMode::ExactFold
            }
            aiperf_core::model::metrics::MetricsStorageMode::Exact => CaptureMode::Retained,
        }
    }
}

/// Everything one execution pipeline needs to build its capture and dispatcher.
///
/// This owns the resolved pipeline inputs, including an optional shared index
/// of immutable source block facts. It carries no request body or session state;
/// its only time value is the monotonic run origin.
pub struct CaptureServiceRequest {
    /// This pipeline's reactor-local clock.
    pub clock: Rc<dyn Clock>,
    /// Monotonic run origin shared by every phase on this timeline.
    pub origin_ns: i64,
    /// Final native metrics policy.
    pub metrics_config: MetricsConfig,
    /// Named retention decisions (see [`RunCapturePolicy`]).
    pub policy: RunCapturePolicy,
    /// Dispatch-ordinal authority for this pipeline.
    pub issuance: Rc<dyn IssuanceAuthority>,
    /// Per-authored-phase global ordinal bases injected into the capture.
    pub phase_ordinal_bases: HashMap<String, usize>,
    /// Final lane destinations; a lane is opened only under exact-fold.
    pub lane_paths: RecordLanePaths,
    /// Lossless distributed checkpoint producer shared by every retention mode.
    pub request_checkpoint: Option<super::capture::RequestCheckpointCapture>,
    /// Run-owned off-reactor writer; required only for an enabled hot native lane.
    pub output_worker: Option<crate::kernel::output_worker::OutputWorkerHandle>,
    /// Authorized selected processor, prepared over the retained results root.
    pub selected_outputs: Option<Rc<crate::kernel::selected_outputs::SelectedOutputCapture>>,
    /// The run's explicit profile artifact contract (native default), carried
    /// to the record lane's raw-row body projection.
    pub profile_contract: aiperf_core::model::report::profile_contract::ProfileArtifactContract,
    /// The already-built request executor this pipeline dispatches through.
    pub execution_backend: Rc<dyn RequestExecutor>,
    /// Effective primary model stamped on each dispatched turn.
    pub model: String,
    /// This shard's executing-worker label, when the pipeline IS the worker.
    pub worker_label: Option<Arc<str>>,
    /// Optional shared original-turn lookup, bound before any record is dispatched.
    pub prefix_cache_lookup: Option<Arc<PrefixCacheLookup>>,
}

/// The capture and the dispatcher bound to it.
pub struct PreparedCaptureService {
    /// Coordinator-side capture; the caller keeps this for finalization.
    pub capture: Rc<RunCapture>,
    /// Turn dispatcher wrapping the backend and the capture. Concrete rather
    /// than `Rc<dyn TurnDispatcher>` so the binding to `capture` stays checkable;
    /// both call sites coerce it on assignment.
    pub dispatcher: Rc<ConfiguredDispatcher>,
    /// Run-owned receiver, configured synchronously before admission.
    pub reports: Rc<CaptureReportPump>,
}

/// Builds one pipeline's [`RunCapture`] and its bound [`ConfiguredDispatcher`].
///
/// A unit struct rather than a free function so other assemblers can name the
/// seam they reuse.
pub struct CaptureService;

impl CaptureService {
    /// Build one pipeline's capture and dispatcher.
    ///
    /// Registers the run-owned report receiver synchronously before admission.
    /// The receiver task starts only on the execution reactor; opening a plane
    /// outside a LocalSet remains supported.
    pub fn build(request: CaptureServiceRequest) -> Result<PreparedCaptureService> {
        let prepared = Self::prepare(request)?;
        prepared.reports.configure()?;
        Ok(prepared)
    }

    /// Construct owners without admitting a report route. Centralized composition
    /// retains this owner across processor configuration errors until execution
    /// workers have shut down, then joins the paired processor threads.
    pub fn prepare(request: CaptureServiceRequest) -> Result<PreparedCaptureService> {
        let is_exact_fold = matches!(
            request
                .policy
                .capture_mode(&request.metrics_config.storage_mode),
            CaptureMode::ExactFold
        );
        let is_selected = request.selected_outputs.is_some();
        let record_lane = request.lane_paths.open(
            is_exact_fold,
            is_selected,
            &request.metrics_config,
            request.profile_contract,
            request.output_worker.as_ref(),
        )?;
        // `with_worker_label(None)` is a no-op, so one unconditional builder
        // chain serves both callers without a branch.
        let capture = Rc::new(
            RunCapture::from_policy(
                request.clock,
                request.origin_ns,
                request.metrics_config,
                request.policy,
                request.issuance,
                request.phase_ordinal_bases,
            )
            .with_prefix_cache_lookup(request.prefix_cache_lookup)
            .with_record_lane(record_lane)
            .with_request_checkpoint(request.request_checkpoint)
            .with_selected_outputs(request.selected_outputs)
            .with_worker_label(request.worker_label)
            .with_outputs_capture(
                is_exact_fold && !is_selected && request.lane_paths.outputs.is_some(),
            ),
        );
        let dispatcher = Rc::new(ConfiguredDispatcher::new(
            request.execution_backend,
            request.model,
            capture.clone(),
        ));
        let reports = dispatcher.reports.clone();
        Ok(PreparedCaptureService {
            capture,
            dispatcher,
            reports,
        })
    }
}

pub async fn cleanup_failed_capture_service<T>(
    backend: &Rc<dyn RequestExecutor>,
    selected: Option<&Rc<crate::kernel::selected_outputs::SelectedOutputCapture>>,
    error: anyhow::Error,
) -> Result<T> {
    let sealed = backend.seal_reports().await;
    let shutdown = backend.shutdown().await;
    let selected = if let Some(selected) = selected {
        selected.abort();
        match selected.close_shard() {
            Ok(pending) => pending.drain().await.map(|_| ()).map_err(Into::into),
            Err(error) => Err(error.into()),
        }
    } else {
        Ok(())
    };
    let result = finish_with_shutdown(Err(error), sealed, "capture setup report seal");
    let result = finish_with_shutdown(result, shutdown, "capture setup backend");
    finish_with_shutdown(result, selected, "capture setup selected output")
}

/// Original capture handles transferred to an external pipeline proof.
#[cfg(feature = "test-util")]
pub struct CaptureServiceProbeParts {
    /// Original capture owner.
    pub capture: Rc<RunCapture>,
    /// Original dispatcher, with the same bound capture.
    pub dispatcher: Rc<dyn aiperf_workloads::scheduling::scheduled::TurnDispatcher>,
    /// Original report receiver and sealing owner.
    pub reports: Rc<CaptureReportPump>,
}

#[cfg(feature = "test-util")]
impl PreparedCaptureService {
    /// Transfer the original handles without configuring a scenario or cloning custody.
    pub fn into_probe_parts(self) -> CaptureServiceProbeParts {
        CaptureServiceProbeParts {
            capture: self.capture,
            dispatcher: self.dispatcher,
            reports: self.reports,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::execute::capture_service::test_executor::InertExecutor;

    use std::path::PathBuf;

    use aiperf_core::clock::SimClock;
    use aiperf_core::model::metrics::MetricsStorageMode;

    fn policy(is_exact_fold: bool) -> RunCapturePolicy {
        RunCapturePolicy {
            is_raw_enabled: false,
            needs_live_record: false,
            needs_adaptive_record: false,
            is_exact_fold,
            drops_agentic_overflow_records: false,
        }
    }

    fn request(policy: RunCapturePolicy, lane_paths: RecordLanePaths) -> CaptureServiceRequest {
        CaptureServiceRequest {
            request_checkpoint: None,
            clock: Rc::new(SimClock::new()),
            origin_ns: 0,
            metrics_config: MetricsConfig::default(),
            policy,
            issuance: crate::kernel::distributed_hooks::issuance_authority_from_env(),
            phase_ordinal_bases: HashMap::new(),
            lane_paths,
            output_worker: None,
            selected_outputs: None,
            execution_backend: Rc::new(InertExecutor),
            model: "test-model".to_owned(),
            worker_label: None,
            prefix_cache_lookup: None,
            profile_contract:
                aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
        }
    }

    #[test]
    fn policy_maps_to_the_existing_capture_modes() {
        assert_eq!(
            policy(true).capture_mode(&MetricsStorageMode::Exact),
            CaptureMode::ExactFold
        );
    }

    #[test]
    fn sketch_storage_wins_over_requested_exact_fold() {
        assert_eq!(
            policy(true).capture_mode(&MetricsStorageMode::Sketch { compression: 100.0 }),
            CaptureMode::Sketch
        );
    }

    #[test]
    fn plain_exact_storage_retains_records() {
        assert_eq!(
            policy(false).capture_mode(&MetricsStorageMode::Exact),
            CaptureMode::Retained
        );
    }

    #[test]
    fn capture_service_opens_no_lane_off_the_fold_path() {
        // Every lane destination is named, yet the retain path must open none of
        // them: the lane is fold-only, as the `is_exact_fold` gate encodes.
        // No file is created, so no temp directory is needed.
        let lane_paths = RecordLanePaths {
            records: Some(aiperf_results::records::RecordArtifact {
                path: PathBuf::from("/nonexistent/records.jsonl"),
                wall_clock: aiperf_results::records::OutputsWallClock::Virtual,
            }),
            raw: Some(aiperf_results::records::RecordArtifact {
                path: PathBuf::from("/nonexistent/raw.jsonl"),
                wall_clock: aiperf_results::records::OutputsWallClock::Virtual,
            }),
            records_csv: Some(PathBuf::from("/nonexistent/records.csv")),
            records_parquet: None,
            outputs: Some(aiperf_results::records::OutputsArtifact {
                path: PathBuf::from("/nonexistent/outputs.json"),
                wall_clock: aiperf_results::records::OutputsWallClock::Virtual,
            }),
            include_trace: true,
        };
        let prepared = CaptureService::build(request(policy(false), lane_paths))
            .expect("retain path opens no lane and cannot fail");
        assert!(prepared.capture.record_lane.is_none());
        assert!(!prepared.capture.capture_outputs_text);
    }

    #[test]
    fn prepared_capture_retains_report_owner_before_route_admission() {
        let prepared = CaptureService::prepare(request(
            policy(false),
            crate::kernel::output_worker::RecordLanePaths::default(),
        ))
        .unwrap();
        prepared.reports.configure().unwrap();
        assert!(prepared.reports.configure().is_err());
        assert!(Rc::ptr_eq(&prepared.capture, &prepared.dispatcher.capture));
    }

    #[test]
    fn capture_service_binds_the_dispatcher_to_its_own_capture() {
        let prepared = CaptureService::build(request(
            policy(false),
            crate::kernel::output_worker::RecordLanePaths::default(),
        ))
        .expect("retain path opens no lane and cannot fail");
        assert!(Rc::ptr_eq(&prepared.capture, &prepared.dispatcher.capture));
    }
}
