// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The local sweep live-view publisher: the `SweepEventV2` producer for one
//! local sweep or multi-run invocation.
//!
//! A sweep or multi-run `profile` invocation serves ONE sweep-scoped
//! [`LiveWebServer`] — the read-only browser surface for the whole sweep —
//! independent of `--ui` (the dashboard is the terminal surface). This module
//! encodes the host's own sweep lifecycle as `SweepEventV2` frames
//! ([`aiperf_core::protocol::sweep_run_event`]) at the loop's existing points
//! — the declared facts (started/spec/plan/cells) up front, admission and
//! execution per trial, the confirmed terminal with its measured headlines,
//! an early-stopped cell, the host-owned cooldown interval, the planner's
//! verdict, and the finished sweep — and queues them on the server's bounded
//! frame ingest, whose drain decodes and reduces them into the sweep
//! projection ([`aiperf_results::live_view::sweep`]). The wire family is the real
//! observation seam: the serving path never sees the publisher's own values,
//! only what the contract decoded and validated.
//!
//! Honesty contract: every published fact is plan-declared or host-observed.
//! Admission, execution, terminal, and sweep start/finish stamps are the
//! host's own observation instants — the host performs those transitions.
//! Nothing is derived from trial rows, and a fact the host does not have
//! stays absent: a local sweep publishes no best-trial recommendation (the
//! planner helper exposes none), no per-trial progress, no worker census, no
//! confidence policy, and no declared concurrency limit. The host DOES hold
//! every trial's parameters and observed outcome, so under one declared
//! objective the verdict carries the host's own observed best as its own
//! fact — never as the planner's recommendation. A frame the contract
//! refuses at encode, or the bounded channel cannot queue, is a counted
//! observation loss — never a sweep failure and never a fabricated value.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use aiperf_core::config::model::phase::SlaFilter as ConfigSlaFilter;
use aiperf_core::config::model::runtime::Runtime;
use aiperf_core::model::report::aggregate_output::RunSummaryObservation;
use aiperf_core::planner_protocol::observation_stat_name;
use aiperf_core::protocol::sweep_run_event::{
    SWEEP_PROTOCOL_VERSION, SweepCellAdmissionV2, SweepCellCompleteV2, SweepCellConvergenceV2,
    SweepCellKeyV2, SweepCellV2, SweepClosureV2, SweepCooldownEndV2, SweepCooldownScopeV2,
    SweepCooldownV2, SweepEventError, SweepEventKindV2, SweepEventV2, SweepExecutionPolicyV2,
    SweepHostObservedBestV2, SweepLifecyclePhaseV2, SweepMetricValueV2, SweepNotRunReasonV2,
    SweepNotRunSlotV2, SweepObjectiveDirectionV2, SweepObjectiveV2, SweepObservationProvenanceV2,
    SweepObservationSourceV2, SweepOutcomeCountsV2, SweepOutcomeV2, SweepParameterAssignmentV2,
    SweepParameterDescriptorV2, SweepParameterValueV2, SweepPhaseV2, SweepPlanCountsV2,
    SweepPlanModeV2, SweepPlanTotalV2, SweepRunChildV2, SweepRunDispositionV2, SweepRunKeyV2,
    SweepRunMetricsSourceV2, SweepRunMetricsV2, SweepRunOrderingV2, SweepRunV2, SweepSlaFilterV2,
    SweepSpecV2, SweepStartedV2, SweepTerminalV2, SweepVerdictRunValueV2, SweepVerdictV2,
};
use aiperf_results::live_view::identity::{LiveIdentity, SubjectKind};
use aiperf_results::live_view::sweep::{
    Objective, ObjectiveDirection, SlaFilter, SweepPhase, SweepRunOutcome, SweepSpec,
};
use aiperf_results::live_view::value::DecimalU64;
use aiperf_workloads::resolve::planner::AdaptiveCellEarlyStop;
use anyhow::Context as _;

use crate::live::web::{LiveWebServer, SweepFrameDropReason};
use crate::sweep::trials::{ProfileRunOutcome, ProfileRunResult};

/// Whether a child run binds its own per-run live web server.
///
/// A sweep or multi-run invocation serves ONE sweep-scoped server
/// ([`SweepLivePublisher`]): a child of it never binds the per-run surface,
/// so the trials never contend for the invocation's one declared api port.
/// A single run (no sweep server) binds its per-run surface.
pub(crate) fn child_binds_per_run_server(sweep_server: bool) -> bool {
    !sweep_server
}

/// The host-owned sweep identity for one invocation, sanitized to the
/// URL-unreserved set exactly like [`crate::live::web::run_identity`]; host-
/// owned and opaque, never a filesystem path, never a Kubernetes
/// namespace/name pair.
pub(crate) fn sweep_identity(raw: &str) -> LiveIdentity {
    let sanitized: String = raw
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.' | '~') {
                character
            } else {
                '-'
            }
        })
        .collect();
    LiveIdentity {
        subject: SubjectKind::Sweep,
        id: if sanitized.is_empty() {
            "sweep".to_owned()
        } else {
            sanitized
        },
        incarnation: DecimalU64(1),
    }
}

/// BLAKE3 key-derivation context for the served sweep id.
const SWEEP_ID_CONTEXT: &str = "aiperf.sweep-live.sweep-id.v1";

/// BLAKE3 key-derivation context for the producer incarnation.
const SWEEP_INCARNATION_CONTEXT: &str = "aiperf.sweep-live.incarnation.v1";

/// One host-owned sweep token for an invocation: `{marker}-` and the first 12
/// hex digits of a BLAKE3 key derivation over the invocation's own run
/// identity, the shape of a benchmark id.
///
/// The run identity is a `benchmark_id` the parent resolved for this
/// invocation, which is fresh for every invocation, so a stale browser URL
/// never resolves to a later invocation's sweep on the reused port, and the
/// token draws no entropy of its own. A distinct context per token keeps the
/// served id, the producer incarnation and the run id itself apart.
fn derived_sweep_token(marker: &str, context: &str, run_identity: &str) -> String {
    let digest = blake3::Hasher::new_derive_key(context)
        .update(run_identity.as_bytes())
        .finalize();
    format!("{marker}-{}", &digest.to_hex()[..12])
}

/// The host's own observation instant. The local sweep host is the producer:
/// when it admits, starts, or confirms a trial (or starts or finishes the
/// sweep), that moment is the producer-observed timestamp the contract
/// carries; it is never derived from another fact.
fn observed_now_ns() -> Option<i64> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    i64::try_from(nanos).ok()
}

/// The plan facts published up front: swept parameter names in plan order,
/// the declared trial ordering, and the declared trials per cell.
#[derive(Clone, Debug)]
pub(crate) struct PlanDeclaration {
    /// Swept parameter names, in plan order.
    pub(crate) params: Vec<String>,
    /// Trial ordering the plan declares (`repeated` or `independent`).
    pub(crate) order: Option<String>,
    /// Trials per cell the plan declares.
    pub(crate) trials_per_cell: Option<u32>,
}

/// A cell's swept values keyed by the plan's parameter names — the same
/// names and values the sweep dashboard displays.
pub(crate) fn cell_values(
    params: &[String],
    cell: &crate::tui::sweep::model::CellPlan,
) -> BTreeMap<String, String> {
    params
        .iter()
        .cloned()
        .zip(cell.values.iter().cloned())
        .collect()
}

/// The static sweep's declared spec: the canonical generator's resolved sweep
/// type, the recipe's Pareto axes as objectives, and the declared
/// service-level filters. No stop policy is declared by a static plan.
pub(crate) fn static_spec(
    sweep_type: Option<&str>,
    recipe_name: Option<&str>,
    sla_filters: &[ConfigSlaFilter],
) -> SweepSpec {
    let objectives = crate::sweep::pareto::resolve_pareto_axes(recipe_name)
        .map(|axes| {
            vec![
                Objective {
                    tag: axes.x_metric.to_owned(),
                    stat: axes.x_stat.to_owned(),
                    direction: if axes.x_minimize {
                        ObjectiveDirection::Lower
                    } else {
                        ObjectiveDirection::Higher
                    },
                },
                Objective {
                    tag: axes.y_metric.to_owned(),
                    stat: axes.y_stat.to_owned(),
                    direction: if axes.y_maximize {
                        ObjectiveDirection::Higher
                    } else {
                        ObjectiveDirection::Lower
                    },
                },
            ]
        })
        .unwrap_or_default();
    SweepSpec {
        sweep_type: sweep_type.map(str::to_owned),
        objectives,
        sla_filters: sla_filters.iter().map(declared_sla_filter).collect(),
        stop_kind: None,
    }
}

/// The adaptive search's declared spec: the `adaptive_search` sweep kind and
/// the observation schema's declared objectives and service-level filters.
pub(crate) fn search_spec(
    objectives: &[aiperf_core::planner_protocol::Objective],
    sla_filters: &[ConfigSlaFilter],
) -> SweepSpec {
    SweepSpec {
        sweep_type: Some("adaptive_search".to_owned()),
        objectives: objectives
            .iter()
            .map(|objective| Objective {
                tag: objective.metric.clone(),
                stat: observation_stat_name(&objective.stat).to_owned(),
                direction: match objective.direction {
                    aiperf_core::planner_protocol::ObjectiveDirection::Maximize => {
                        ObjectiveDirection::Higher
                    }
                    aiperf_core::planner_protocol::ObjectiveDirection::Minimize => {
                        ObjectiveDirection::Lower
                    }
                },
            })
            .collect(),
        sla_filters: sla_filters.iter().map(declared_sla_filter).collect(),
        stop_kind: None,
    }
}

/// The terminal sweep phase from the host's own end-of-sweep determination:
/// cancelled, finished with some trials failed, or finished successfully. A
/// sweep the host did not see end (an infrastructure error propagates
/// instead) publishes no terminal phase at all.
pub(crate) fn end_phase(is_cancelled: bool, any_trial_failed: bool) -> SweepPhase {
    if is_cancelled {
        SweepPhase::Cancelled
    } else if any_trial_failed {
        SweepPhase::PartiallyFailed
    } else {
        SweepPhase::Succeeded
    }
}

/// The publisher's wire state: frame sequencing and the host's own ledger of
/// what it declared, admitted, and confirmed — the facts `sweep_terminal`
/// accounts for at [`SweepLivePublisher::finish`]. The host performs every
/// one of these transitions, so they are host-observed facts, never derived
/// from the projection.
#[derive(Default)]
struct SweepWireState {
    /// The next global sequence across all kinds of this incarnation.
    sequence: u64,
    /// The next revision of the sweep phase stream.
    phase_revision: u64,
    /// Declared cells by plan index.
    cells: BTreeMap<u32, CellWire>,
    /// Admitted trials by child identity.
    trials: BTreeMap<String, TrialWire>,
    /// The next attempt identity per (cell, trial) coordinate: a retry
    /// carries a NEW trial identity, and the coordinate alone never
    /// identifies one.
    next_attempt: BTreeMap<(u32, u32), u32>,
    /// The latest confirmed terminal per (cell, trial) coordinate.
    coordinate_outcomes: BTreeMap<(u32, u32), SweepRunOutcome>,
    /// Child identities already counted at a confirmed terminal, so a
    /// duplicate terminal observation never counts twice.
    terminal_counted: BTreeSet<String>,
    /// The declared objectives (`tag`, `stat`, direction), in plan order —
    /// the ranking axis of the host's own observed best.
    objectives: Vec<Objective>,
    /// The measured headline of every confirmed-completed trial the host
    /// observed, by (cell, trial) coordinate — the observations the host's
    /// own observed best folds at the verdict.
    completed_headlines: BTreeMap<(u32, u32), BTreeMap<String, f64>>,
}

impl SweepWireState {
    fn next_sequence(&mut self) -> u64 {
        let sequence = self.sequence;
        self.sequence += 1;
        sequence
    }

    fn next_phase_revision(&mut self) -> u64 {
        let revision = self.phase_revision;
        self.phase_revision += 1;
        revision
    }
}

/// The host's ledger of one declared cell.
struct CellWire {
    /// The host-minted cell identity on the wire.
    cell_id: String,
    /// The next revision of this cell's stream.
    revision: u64,
    /// Trials the plan declares for this cell.
    trials_planned: u32,
    /// Trial coordinates the host has admitted.
    admitted: BTreeSet<u32>,
    /// Confirmed-completed trials whose summary arrived — the samples the
    /// projection's aggregate folds.
    samples: u32,
    /// The cell's swept values (the redacted public projection), keyed by
    /// the plan's parameter names.
    values: BTreeMap<String, String>,
}

/// The host's ledger of one admitted trial.
struct TrialWire {
    cell_index: u32,
    trial: u32,
    attempt: u32,
    /// The next revision of this trial's stream.
    revision: u64,
}

/// The host-minted cell identity for a plan index: stable for the whole
/// sweep, opaque to the consumer, never a mutable display name.
fn cell_wire_id(index: u32) -> String {
    format!("cell-{index}")
}

/// The local sweep host's publisher: encodes the sweep loop's lifecycle as
/// `SweepEventV2` frames onto the invocation's one sweep-scoped server.
///
/// Cheap to clone; every clone drives the same wire state and the same
/// projection, and the server stops when the last one drops. Emission is
/// synchronous, bounded, and holds no lock across an await, so the publisher
/// never stalls the sweep loop; a frame the contract refuses at encode or
/// the bounded channel cannot queue is a counted observation loss.
#[derive(Clone)]
pub(crate) struct SweepLivePublisher {
    server: Arc<LiveWebServer>,
    /// The served sweep identity id (the wire `sweep_id`).
    sweep_id: String,
    /// The producer's incarnation: a host-minted token, never a mutable
    /// display name.
    incarnation: String,
    wire: Arc<Mutex<SweepWireState>>,
}

impl SweepLivePublisher {
    /// Start the invocation's sweep-scoped server when the resolved runtime
    /// declares an api port; without one the surface is disabled (`None`),
    /// the same contract as the per-run surface. A requested listener that
    /// cannot bind refuses the sweep.
    ///
    /// `run_identity` is a `benchmark_id` the parent resolved for this
    /// invocation (a static sweep's first scheduled run, an adaptive search's
    /// base run); the served sweep id and the producer incarnation derive from
    /// it ([`derived_sweep_token`]).
    ///
    /// Nothing is published yet: [`SweepLivePublisher::declare`] emits the
    /// declared facts before the first cell.
    pub(crate) fn start(
        runtime: Option<&Runtime>,
        run_identity: &str,
    ) -> anyhow::Result<Option<Self>> {
        let Some(runtime) = runtime else {
            return Ok(None);
        };
        let Some(port) = runtime.api_port else {
            return Ok(None);
        };
        let host = runtime
            .api_host
            .as_deref()
            .unwrap_or(crate::common::web_bind::DEFAULT_HOST);
        let identity = sweep_identity(&derived_sweep_token(
            "sweep",
            SWEEP_ID_CONTEXT,
            run_identity,
        ));
        let sweep_id = identity.id.clone();
        let server = LiveWebServer::start_sweep(host, port, identity)
            .with_context(|| format!("start the sweep live web listener on {host}:{port}"))?;
        Ok(Some(Self {
            server: Arc::new(server),
            sweep_id,
            incarnation: derived_sweep_token("host", SWEEP_INCARNATION_CONTEXT, run_identity),
            wire: Arc::new(Mutex::new(SweepWireState::default())),
        }))
    }

    fn lock(&self) -> MutexGuard<'_, SweepWireState> {
        self.wire.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Encodes one event and queues it on the server's bounded frame ingest.
    /// A frame the contract refuses at encode is a counted observation loss,
    /// never a sweep failure.
    fn ship(&self, event: SweepEventV2) {
        match event.encode() {
            Ok(frame) => self.server.emit_sweep_frame(frame),
            Err(error) => {
                tracing::warn!(%error, kind = event.kind().as_str(), "the sweep frame failed contract validation at encode");
                self.server.note_sweep_frame_dropped(match &error {
                    SweepEventError::Oversize { .. } => SweepFrameDropReason::Oversized,
                    _ => SweepFrameDropReason::Refused,
                });
            }
        }
    }

    /// The host's observation instant for one frame, or a counted refusal:
    /// the envelope stamps when the producer SAW the fact, so a host clock
    /// failure cannot be papered over with a fabricated stamp.
    fn stamped(&self) -> Option<i64> {
        let now = observed_now_ns();
        if now.is_none() {
            tracing::warn!("the host clock read failed; the sweep observation is a counted loss");
            self.server
                .note_sweep_frame_dropped(SweepFrameDropReason::Refused);
        }
        now
    }

    /// Publish the declared facts before the first cell: the plan and sweep
    /// identity (`sweep_started`), the declared spec (`sweep_spec`), and the
    /// running transition with the host-observed start (`sweep_phase`).
    pub(crate) fn declare(
        &mut self,
        model: Option<&str>,
        total_variations: Option<u32>,
        runs_planned: Option<u32>,
        spec: SweepSpec,
        plan: &PlanDeclaration,
    ) {
        let Some(now) = self.stamped() else { return };
        let plan_mode = if spec.sweep_type.as_deref() == Some("adaptive_search") {
            SweepPlanModeV2::Open
        } else {
            SweepPlanModeV2::Fixed
        };
        let ordering = plan.order.as_deref().and_then(|spelling| {
            SweepRunOrderingV2::parse(spelling).or_else(|| {
                // A spelling outside the family's vocabulary cannot be
                // carried honestly; the frame still declares everything else.
                tracing::warn!(
                    spelling,
                    "the plan's trial ordering is outside the sweep wire vocabulary"
                );
                None
            })
        });
        let mut state = self.lock();
        // The declared objectives are the ranking axis of the host's own
        // observed best at the verdict.
        state.objectives = spec.objectives.clone();
        let sweep_id = self.sweep_id.clone();
        let incarnation = self.incarnation.clone();
        self.ship(SweepEventV2::SweepStarted(SweepStartedV2 {
            protocol_version: SWEEP_PROTOCOL_VERSION,
            event: SweepEventKindV2::SweepStarted,
            sequence: state.next_sequence(),
            sweep_id: sweep_id.clone(),
            incarnation: incarnation.clone(),
            observed_at_ns: now,
            revision: None,
            plan_mode,
            model: model.map(str::to_owned),
            // The local host is the sweep's authority, not a re-publisher
            // over stored rows: no store provenance.
            store: None,
            total_variations,
            runs_planned,
            parameters: plan
                .params
                .iter()
                .map(|name| SweepParameterDescriptorV2 {
                    name: name.clone(),
                    // The host declares the public names; it holds only the
                    // redacted text projection of the plan, so it never mints
                    // a value kind.
                    value_kind: None,
                })
                .collect(),
            // The declared run count is exactly the cap the host admits up
            // to (the total of a fixed plan, the bound of an open one); a
            // host without one declares none.
            trial_ceiling: runs_planned,
            plan_total: runs_planned.map(|total| match plan_mode {
                SweepPlanModeV2::Fixed => SweepPlanTotalV2::Known { total },
                SweepPlanModeV2::Open => SweepPlanTotalV2::UpperBound { bound: total },
            }),
            execution: SweepExecutionPolicyV2 {
                ordering,
                max_concurrent_trials: None,
                trials_per_cell: plan.trials_per_cell,
            },
            confidence: None,
        }));
        self.ship(SweepEventV2::SweepSpec(SweepSpecV2 {
            protocol_version: SWEEP_PROTOCOL_VERSION,
            event: SweepEventKindV2::SweepSpec,
            sequence: state.next_sequence(),
            sweep_id: sweep_id.clone(),
            incarnation: incarnation.clone(),
            observed_at_ns: now,
            revision: None,
            sweep_type: spec.sweep_type.clone(),
            objectives: spec
                .objectives
                .iter()
                .map(|objective| SweepObjectiveV2 {
                    tag: objective.tag.clone(),
                    stat: objective.stat.clone(),
                    direction: match objective.direction {
                        ObjectiveDirection::Higher => SweepObjectiveDirectionV2::Higher,
                        ObjectiveDirection::Lower => SweepObjectiveDirectionV2::Lower,
                    },
                })
                .collect(),
            sla_filters: spec
                .sla_filters
                .iter()
                .map(|filter| SweepSlaFilterV2 {
                    tag: filter.tag.clone(),
                    stat: filter.stat.clone(),
                    op: filter.op.clone(),
                    threshold: filter.threshold,
                })
                .collect(),
            stop_kind: spec.stop_kind.clone(),
        }));
        let phase_revision = state.next_phase_revision();
        self.ship(SweepEventV2::SweepPhase(SweepPhaseV2 {
            protocol_version: SWEEP_PROTOCOL_VERSION,
            event: SweepEventKindV2::SweepPhase,
            sequence: state.next_sequence(),
            sweep_id,
            incarnation,
            observed_at_ns: now,
            revision: Some(phase_revision),
            phase: SweepLifecyclePhaseV2::Running,
            started_at_ns: Some(now),
            finished_at_ns: None,
        }));
    }

    /// A cell (variation) of the plan: up front for a static plan, per
    /// proposal for an open adaptive search. The local host admits every
    /// cell it publishes — a static plan declares cells it will run, and a
    /// proposal it publishes is the one it is about to execute — so the
    /// admission state is `admitted`.
    pub(crate) fn cell(
        &self,
        index: u32,
        label: &str,
        values: BTreeMap<String, String>,
        trials_planned: u32,
    ) {
        let Some(now) = self.stamped() else { return };
        let mut state = self.lock();
        let (cell_id, revision) = {
            let cell = state.cells.entry(index).or_insert_with(|| CellWire {
                cell_id: cell_wire_id(index),
                revision: 0,
                trials_planned,
                admitted: BTreeSet::new(),
                samples: 0,
                values: BTreeMap::new(),
            });
            cell.trials_planned = trials_planned;
            cell.values = values.clone();
            let revision = cell.revision;
            cell.revision += 1;
            (cell.cell_id.clone(), revision)
        };
        self.ship(SweepEventV2::SweepCell(SweepCellV2 {
            protocol_version: SWEEP_PROTOCOL_VERSION,
            event: SweepEventKindV2::SweepCell,
            sequence: state.next_sequence(),
            sweep_id: self.sweep_id.clone(),
            incarnation: self.incarnation.clone(),
            observed_at_ns: now,
            revision: Some(revision),
            cell: SweepCellKeyV2 {
                cell_id,
                ordinal: index,
            },
            label: Some(label.to_owned()),
            // The redacted public projection carries the rendered values as
            // text; the host does not re-parse its own display strings into
            // typed values.
            parameters: values
                .iter()
                .map(|(name, value)| SweepParameterAssignmentV2 {
                    name: name.clone(),
                    value: SweepParameterValueV2::Text {
                        value: value.clone(),
                    },
                })
                .collect(),
            admission: SweepCellAdmissionV2::Admitted,
            trials_planned: Some(trials_planned),
        }));
    }

    /// The host scheduler admitted a trial; it has not begun executing (the
    /// publisher announces that from the child spawn).
    pub(crate) fn run_started(&self, id: &str, cell_index: u32, trial: u32) {
        let Some(now) = self.stamped() else { return };
        let mut state = self.lock();
        let attempt_entry = state.next_attempt.entry((cell_index, trial)).or_insert(0);
        let attempt = *attempt_entry;
        *attempt_entry += 1;
        let revision = {
            let trial_wire = state
                .trials
                .entry(id.to_owned())
                .or_insert_with(|| TrialWire {
                    cell_index,
                    trial,
                    attempt,
                    revision: 0,
                });
            let revision = trial_wire.revision;
            trial_wire.revision += 1;
            revision
        };
        state
            .cells
            .entry(cell_index)
            .or_insert_with(|| CellWire {
                cell_id: cell_wire_id(cell_index),
                revision: 0,
                trials_planned: 0,
                admitted: BTreeSet::new(),
                samples: 0,
                values: BTreeMap::new(),
            })
            .admitted
            .insert(trial);
        self.ship(SweepEventV2::SweepRun(SweepRunV2 {
            protocol_version: SWEEP_PROTOCOL_VERSION,
            event: SweepEventKindV2::SweepRun,
            sequence: state.next_sequence(),
            sweep_id: self.sweep_id.clone(),
            incarnation: self.incarnation.clone(),
            observed_at_ns: now,
            revision: Some(revision),
            trial: SweepRunKeyV2 {
                cell_id: cell_wire_id(cell_index),
                repetition_index: trial,
                execution_index: attempt,
            },
            disposition: SweepRunDispositionV2::Admitted {},
            child: Some(SweepRunChildV2::Local {
                benchmark_id: id.to_owned(),
            }),
            provenance: SweepObservationProvenanceV2 {
                source: SweepObservationSourceV2::HostLedger,
                resource_revision: None,
                cadence_ns: None,
            },
            started_at_ns: None,
            finished_at_ns: None,
            metrics: None,
        }));
    }

    /// The trial's child process is up: it has begun executing.
    pub(crate) fn trial_executing(&self, id: &str) {
        let Some(now) = self.stamped() else { return };
        let mut state = self.lock();
        let Some(trial_wire) = state.trials.get_mut(id) else {
            // An execution observation for a trial the host never admitted
            // has no honest identity to emit — a counted gap, never a
            // synthesized admission.
            tracing::warn!(id, "trial execution observed for an unadmitted trial");
            drop(state);
            self.server
                .note_sweep_frame_dropped(SweepFrameDropReason::Refused);
            return;
        };
        let revision = trial_wire.revision;
        trial_wire.revision += 1;
        let key = SweepRunKeyV2 {
            cell_id: cell_wire_id(trial_wire.cell_index),
            repetition_index: trial_wire.trial,
            execution_index: trial_wire.attempt,
        };
        self.ship(SweepEventV2::SweepRun(SweepRunV2 {
            protocol_version: SWEEP_PROTOCOL_VERSION,
            event: SweepEventKindV2::SweepRun,
            sequence: state.next_sequence(),
            sweep_id: self.sweep_id.clone(),
            incarnation: self.incarnation.clone(),
            observed_at_ns: now,
            revision: Some(revision),
            trial: key,
            disposition: SweepRunDispositionV2::Running {},
            child: Some(SweepRunChildV2::Local {
                benchmark_id: id.to_owned(),
            }),
            provenance: SweepObservationProvenanceV2 {
                source: SweepObservationSourceV2::HostLedger,
                resource_revision: None,
                cadence_ns: None,
            },
            started_at_ns: Some(now),
            finished_at_ns: None,
            metrics: None,
        }));
    }

    /// The host confirmed a trial's terminal; a successful terminal's
    /// measured statistics follow as a second revision of the trial stream
    /// carrying the headline as observed metrics. A failed or cancelled
    /// trial contributes no measured value, and a missing summary stays
    /// unavailable — never a zero-valued success.
    pub(crate) fn run_finished(&self, id: &str, end: crate::sweep::dashboard::RunEnd<'_>) {
        let (outcome, headline) = match end {
            crate::sweep::dashboard::RunEnd::Succeeded(summary) => {
                (SweepRunOutcome::Succeeded, headline_values(summary))
            }
            crate::sweep::dashboard::RunEnd::Failed(_) => {
                (SweepRunOutcome::Failed, BTreeMap::new())
            }
            crate::sweep::dashboard::RunEnd::Cancelled => {
                (SweepRunOutcome::Cancelled, BTreeMap::new())
            }
        };
        let Some(now) = self.stamped() else { return };
        let disposition = match outcome {
            SweepRunOutcome::Succeeded => SweepRunDispositionV2::Completed {},
            SweepRunOutcome::Failed => SweepRunDispositionV2::Failed {},
            SweepRunOutcome::Cancelled => SweepRunDispositionV2::Cancelled {},
        };
        let mut state = self.lock();
        let Some(trial_wire) = state.trials.get_mut(id) else {
            // A terminal for a trial the host never admitted has no honest
            // identity to emit — a counted gap, never a synthesized trial.
            tracing::warn!(id, "a terminal was observed for an unadmitted trial");
            drop(state);
            self.server
                .note_sweep_frame_dropped(SweepFrameDropReason::Refused);
            return;
        };
        let cell_index = trial_wire.cell_index;
        let coordinate_trial = trial_wire.trial;
        let key = SweepRunKeyV2 {
            cell_id: cell_wire_id(cell_index),
            repetition_index: coordinate_trial,
            execution_index: trial_wire.attempt,
        };
        let terminal_revision = trial_wire.revision;
        trial_wire.revision += 1;
        let metrics_revision = trial_wire.revision;
        // The host's own terminal ledger: the first confirmed terminal per
        // child identity counts (a duplicate never counts twice); the latest
        // per coordinate is the coordinate's outcome.
        if state.terminal_counted.insert(id.to_owned()) {
            state
                .coordinate_outcomes
                .insert((cell_index, coordinate_trial), outcome);
            if outcome == SweepRunOutcome::Succeeded && !headline.is_empty() {
                // The host observed this trial's parameters (its cell) and
                // its measured headline — the pair the host's own observed
                // best folds at the verdict.
                state
                    .completed_headlines
                    .insert((cell_index, coordinate_trial), headline.clone());
                if let Some(cell) = state.cells.get_mut(&cell_index) {
                    cell.samples += 1;
                }
            }
        }
        let frame = |state: &mut SweepWireState,
                     revision: u64,
                     finished_at_ns: Option<i64>,
                     metrics: Option<SweepRunMetricsV2>| {
            SweepEventV2::SweepRun(SweepRunV2 {
                protocol_version: SWEEP_PROTOCOL_VERSION,
                event: SweepEventKindV2::SweepRun,
                sequence: state.next_sequence(),
                sweep_id: self.sweep_id.clone(),
                incarnation: self.incarnation.clone(),
                observed_at_ns: now,
                revision: Some(revision),
                trial: key.clone(),
                disposition,
                child: Some(SweepRunChildV2::Local {
                    benchmark_id: id.to_owned(),
                }),
                provenance: SweepObservationProvenanceV2 {
                    source: SweepObservationSourceV2::HostLedger,
                    resource_revision: None,
                    cadence_ns: None,
                },
                started_at_ns: None,
                finished_at_ns,
                metrics,
            })
        };
        let terminal = frame(&mut state, terminal_revision, Some(now), None);
        self.ship(terminal);
        // The headline rides its own revision so a refused summary loses only
        // the metrics frame: the confirmed terminal already arrived and the
        // trial's summary honestly stays pending. A headline that does not fit
        // is a real loss, not a detail — the trial never reaches an
        // authoritative statistic and the cell stays unmeasured — so the wire
        // bound is sized to admit a real summary and a refusal here is logged
        // and counted like any other drop.
        let values: Vec<SweepMetricValueV2> = headline
            .iter()
            .filter(|(_, value)| value.is_finite())
            .map(|(name, value)| SweepMetricValueV2 {
                name: name.clone(),
                value: *value,
            })
            .collect();
        if !values.is_empty() {
            if let Some(trial_wire) = state.trials.get_mut(id) {
                trial_wire.revision += 1;
            }
            let headline = frame(
                &mut state,
                metrics_revision,
                None,
                Some(SweepRunMetricsV2::Observed {
                    source: SweepRunMetricsSourceV2::FinalizedSummary,
                    values,
                }),
            );
            self.ship(headline);
        }
        // A failed or cancelled trial emits no metrics frame at all. The wire
        // has an explicit `unavailable` state for "no summary is coming", but
        // no consumer reads it: the reducer derives the same fact from the
        // terminal's own outcome, and a frame nothing consumes is traffic that
        // can only go stale. The view's `summary_pending` is false for a
        // non-successful terminal without it.
    }

    /// Replay one durable adaptive cell and its actual early-stop cause.
    /// Only an authored convergence stop below the trial ceiling emits
    /// skipped-by-convergence slots; full or infrastructure-shortened cells
    /// never acquire that label.
    pub(crate) fn replay_cell(
        &self,
        index: u32,
        label: &str,
        values: BTreeMap<String, String>,
        trials_planned: u32,
        results: &[ProfileRunResult],
        early_stop: Option<AdaptiveCellEarlyStop>,
    ) {
        self.cell(index, label, values, trials_planned);
        for result in results {
            self.replay_trial(index, result);
        }
        if matches!(early_stop, Some(AdaptiveCellEarlyStop::Convergence))
            && results.len() < trials_planned as usize
        {
            self.cell_converged(index);
        }
    }

    /// Replay one durable adaptive trial into a resumed invocation's fresh
    /// publisher. The recovered identifier is scoped by cell and trial so the
    /// user-visible `run_0001` labels from different cells cannot collide; it
    /// is an observation-ledger key, not a claim about the old process's ID.
    pub(crate) fn replay_trial(&self, cell_index: u32, result: &ProfileRunResult) {
        let id = format!(
            "replayed-native-trial-{cell_index:08}-run-{:04}",
            result.zero_based_index.saturating_add(1)
        );
        self.run_started(&id, cell_index, result.zero_based_index);
        let end = match &result.outcome {
            ProfileRunOutcome::Succeeded(summary) => {
                crate::sweep::dashboard::RunEnd::Succeeded(summary)
            }
            ProfileRunOutcome::Failed { error } => {
                crate::sweep::dashboard::RunEnd::Failed(error.clone().unwrap_or_default())
            }
            ProfileRunOutcome::Cancelled { .. } => crate::sweep::dashboard::RunEnd::Cancelled,
        };
        self.run_finished(&id, end);
    }

    /// The host stopped a cell before its trial ceiling (converged early).
    /// The cell's trials it never admitted are explicit skipped-by-convergence
    /// slots — not cancellations; the aggregate authority is the projection,
    /// so the wire carries no reconstructed statistics.
    pub(crate) fn cell_converged(&self, index: u32) {
        let Some(now) = self.stamped() else { return };
        let mut state = self.lock();
        let Some(cell) = state.cells.get(&index) else {
            tracing::warn!(index, "convergence observed for an undeclared cell");
            drop(state);
            self.server
                .note_sweep_frame_dropped(SweepFrameDropReason::Refused);
            return;
        };
        let (cell_id, trials_planned, samples, not_run) = (
            cell.cell_id.clone(),
            cell.trials_planned,
            cell.samples,
            (0..cell.trials_planned)
                .filter(|trial| !cell.admitted.contains(trial))
                .map(|trial| SweepNotRunSlotV2 {
                    trial,
                    reason: SweepNotRunReasonV2::SkippedByConvergence,
                })
                .collect::<Vec<_>>(),
        );
        let frame = SweepEventV2::SweepCellComplete(SweepCellCompleteV2 {
            protocol_version: SWEEP_PROTOCOL_VERSION,
            event: SweepEventKindV2::SweepCellComplete,
            sequence: state.next_sequence(),
            sweep_id: self.sweep_id.clone(),
            incarnation: self.incarnation.clone(),
            observed_at_ns: now,
            revision: None,
            cell: SweepCellKeyV2 {
                cell_id,
                ordinal: index,
            },
            trials_planned,
            samples,
            target_samples: None,
            statistics: None,
            convergence: SweepCellConvergenceV2::Converged,
            not_run,
        });
        self.ship(frame);
    }

    /// The host entered a cooldown of `seconds` before its next trial — a
    /// host-owned sweep-global pause.
    pub(crate) fn cooldown(&self, seconds: f64) {
        let Some(now) = self.stamped() else { return };
        // The declared duration must be a finite, positive interval of whole
        // nanoseconds to ride the wire.
        let nanos = seconds * 1e9;
        if !nanos.is_finite() || nanos < 1.0 || nanos > u64::MAX as f64 {
            tracing::warn!(
                seconds,
                "the declared cooldown cannot be carried on the sweep wire"
            );
            self.server
                .note_sweep_frame_dropped(SweepFrameDropReason::Refused);
            return;
        }
        let mut state = self.lock();
        self.ship(SweepEventV2::SweepCooldown(SweepCooldownV2 {
            protocol_version: SWEEP_PROTOCOL_VERSION,
            event: SweepEventKindV2::SweepCooldown,
            sequence: state.next_sequence(),
            sweep_id: self.sweep_id.clone(),
            incarnation: self.incarnation.clone(),
            observed_at_ns: now,
            revision: None,
            scope: SweepCooldownScopeV2::Sweep {},
            started_at_ns: now,
            duration_ns: nanos.round() as u64,
        }));
    }

    /// The host left its cooldown and may admit the next trial.
    ///
    /// The view carries the cooldown only while one is in force, so a page
    /// never shows a stale interval as if it were still running; the end is
    /// the host's own observation at its own instant, never derived from the
    /// declared duration.
    pub(crate) fn cooldown_ended(&self) {
        let Some(now) = self.stamped() else { return };
        let mut state = self.lock();
        self.ship(SweepEventV2::SweepCooldownEnd(SweepCooldownEndV2 {
            protocol_version: SWEEP_PROTOCOL_VERSION,
            event: SweepEventKindV2::SweepCooldownEnd,
            sequence: state.next_sequence(),
            sweep_id: self.sweep_id.clone(),
            incarnation: self.incarnation.clone(),
            observed_at_ns: now,
            revision: None,
            scope: SweepCooldownScopeV2::Sweep {},
        }));
    }

    /// The planner stopped the search, with the reason it gave.
    ///
    /// `convergence_reason` is the planner's own vocabulary — the same string
    /// the artifact records — and the verdict's `stop_kind` is the closed
    /// classification the dashboards switch on, derived here exactly as the
    /// operator derives it from `search_history.json`: no reason means the
    /// search was cancelled or interrupted, either budget spelling means it ran
    /// out of iterations, and any other reason is a convergence. Passing the
    /// reason through as `stop_kind` would leave a converging search rendering
    /// as `(null)` in the dashboard's convergence note.
    ///
    /// The local planner publishes why it stopped and nothing else: it exposes
    /// no recommended trial and no boundary summary, so the verdict carries the
    /// classification, the reason, and the host's own iteration count, and no
    /// planner recommendation. A page therefore reports that no
    /// recommendation was published rather than inventing a winner from trial
    /// rows — `best_trials` is the planner's alone and a host-derived value
    /// never fills it.
    ///
    /// What the host DOES know is every trial it drove: its parameters and
    /// its observed outcome. Under exactly one declared objective the best
    /// observed trial is a real, host-held fact, so the verdict carries it as
    /// `host_observed_best` — distinct from the planner's recommendation.
    /// With no declared objective, no completed trial, or several objectives
    /// (a single pick would invent a cross-objective trade-off the host never
    /// declared), the fact stays absent; one is never synthesized.
    pub(crate) fn verdict(&self, convergence_reason: Option<&str>, iteration_count: Option<u32>) {
        let stop_kind = match convergence_reason {
            None => "incomplete",
            Some("max_iterations" | "budget_exhausted") => "budget_exhausted",
            Some(_) => "converged",
        };
        let Some(now) = self.stamped() else { return };
        let mut state = self.lock();
        let host_observed_best = match state.objectives.as_slice() {
            [objective] => {
                let key = format!("{}.{}", objective.tag, objective.stat);
                // The best observed finite value of the declared objective;
                // ties keep the earliest-observed coordinate.
                let mut best: Option<((u32, u32), f64)> = None;
                for (coordinate, headline) in &state.completed_headlines {
                    let Some(value) = headline.get(&key).filter(|value| value.is_finite()) else {
                        continue;
                    };
                    let better = match best {
                        None => true,
                        Some((_, best_value)) => match objective.direction {
                            ObjectiveDirection::Higher => *value > best_value,
                            ObjectiveDirection::Lower => *value < best_value,
                        },
                    };
                    if better {
                        best = Some((*coordinate, *value));
                    }
                }
                best.and_then(|((cell_index, _), value)| {
                    let values: Vec<SweepVerdictRunValueV2> = state
                        .cells
                        .get(&cell_index)?
                        .values
                        .iter()
                        .map(|(name, value)| SweepVerdictRunValueV2 {
                            name: name.clone(),
                            value: value.clone(),
                        })
                        .collect();
                    // A best whose variation values the host never published
                    // cannot be named; the fact stays absent rather than
                    // synthesized.
                    if values.is_empty() {
                        return None;
                    }
                    Some(SweepHostObservedBestV2 {
                        values,
                        objectives: vec![SweepMetricValueV2 {
                            name: key.clone(),
                            value,
                        }],
                    })
                })
            }
            _ => None,
        };
        self.ship(SweepEventV2::SweepVerdict(SweepVerdictV2 {
            protocol_version: SWEEP_PROTOCOL_VERSION,
            event: SweepEventKindV2::SweepVerdict,
            sequence: state.next_sequence(),
            sweep_id: self.sweep_id.clone(),
            incarnation: self.incarnation.clone(),
            observed_at_ns: now,
            revision: None,
            stop_kind: Some(stop_kind.to_owned()),
            iteration_count,
            // The local planner exposes no recommendation list, no filter
            // accounting and no boundary: every one stays absent rather than
            // invented. The reason it did give is published verbatim.
            best_trials: None,
            best_trials_truncated: None,
            sla_filter_count: None,
            convergence_reason: convergence_reason.map(str::to_owned),
            boundary: None,
            host_observed_best,
        }));
    }

    /// The host declared the sweep finished with `phase` (its own end-of-sweep
    /// determination, via [`end_phase`]): the terminal phase transition with
    /// the host-observed finish, then the terminal accounting over the closed
    /// plan from the host's own ledger — every declared cell, every admitted
    /// coordinate, the latest confirmed outcome per coordinate, and the
    /// planned coordinates it never admitted. A sweep the host did not see
    /// end (an infrastructure error propagates instead) publishes no terminal
    /// at all, and an admitted trial the host never confirmed is an explicit
    /// incomplete closure, never accounted success.
    pub(crate) fn finish(&self, phase: SweepPhase) {
        let Some(now) = self.stamped() else { return };
        let wire_phase = match phase {
            SweepPhase::Pending => SweepLifecyclePhaseV2::Pending,
            SweepPhase::Running => SweepLifecyclePhaseV2::Running,
            SweepPhase::Aggregating => SweepLifecyclePhaseV2::Aggregating,
            SweepPhase::Succeeded => SweepLifecyclePhaseV2::Succeeded,
            SweepPhase::Failed => SweepLifecyclePhaseV2::Failed,
            SweepPhase::PartiallyFailed => SweepLifecyclePhaseV2::PartiallyFailed,
            SweepPhase::Cancelled => SweepLifecyclePhaseV2::Cancelled,
            // Archived is a store concern and an unclassifiable phase is not
            // a fact the host observed; neither rides the wire.
            SweepPhase::Archived | SweepPhase::Unknown => {
                tracing::warn!(
                    ?phase,
                    "the sweep finished in a phase the wire family cannot carry"
                );
                self.server
                    .note_sweep_frame_dropped(SweepFrameDropReason::Refused);
                return;
            }
        };
        let Some(outcome) = (match wire_phase {
            // A sweep that finished its plan completed — with some variations
            // failed it STILL completed, and the failed count says so.
            SweepLifecyclePhaseV2::Succeeded | SweepLifecyclePhaseV2::PartiallyFailed => {
                Some(SweepOutcomeV2::Completed)
            }
            SweepLifecyclePhaseV2::Failed => Some(SweepOutcomeV2::Failed),
            SweepLifecyclePhaseV2::Cancelled => Some(SweepOutcomeV2::Cancelled),
            _ => None,
        }) else {
            // A non-terminal phase is not a sweep terminal.
            tracing::warn!(
                ?phase,
                "the sweep finish was declared with a non-terminal phase"
            );
            self.server
                .note_sweep_frame_dropped(SweepFrameDropReason::Refused);
            return;
        };
        let mut state = self.lock();
        let phase_revision = state.next_phase_revision();
        self.ship(SweepEventV2::SweepPhase(SweepPhaseV2 {
            protocol_version: SWEEP_PROTOCOL_VERSION,
            event: SweepEventKindV2::SweepPhase,
            sequence: state.next_sequence(),
            sweep_id: self.sweep_id.clone(),
            incarnation: self.incarnation.clone(),
            observed_at_ns: now,
            revision: Some(phase_revision),
            phase: wire_phase,
            started_at_ns: None,
            finished_at_ns: Some(now),
        }));
        let planned = state
            .cells
            .values()
            .map(|cell| u64::from(cell.trials_planned))
            .sum::<u64>();
        let admitted = state
            .cells
            .values()
            .map(|cell| cell.admitted.len() as u64)
            .sum::<u64>();
        let confirmed = state.coordinate_outcomes.len() as u64;
        let mut completed = 0_u64;
        let mut failed = 0_u64;
        let mut cancelled = 0_u64;
        for outcome in state.coordinate_outcomes.values() {
            match outcome {
                SweepRunOutcome::Succeeded => completed += 1,
                SweepRunOutcome::Failed => failed += 1,
                SweepRunOutcome::Cancelled => cancelled += 1,
            }
        }
        // Planned coordinates the host never admitted never ran because the
        // sweep ended first — an explicit not-run, never a cancellation.
        let not_run = planned.saturating_sub(admitted);
        // Admitted coordinates with no confirmed terminal are unaccounted:
        // the closure says so explicitly rather than claiming coverage.
        let unaccounted = admitted.saturating_sub(confirmed);
        let closure = if unaccounted == 0 && confirmed + not_run == planned {
            SweepClosureV2::Complete {}
        } else {
            SweepClosureV2::Incomplete {
                reason: format!(
                    "{unaccounted} admitted trial(s) never reached a confirmed terminal"
                ),
            }
        };
        let as_u32 = |count: u64| u32::try_from(count).unwrap_or(u32::MAX);
        let cells = as_u32(state.cells.len() as u64);
        self.ship(SweepEventV2::SweepTerminal(SweepTerminalV2 {
            protocol_version: SWEEP_PROTOCOL_VERSION,
            event: SweepEventKindV2::SweepTerminal,
            sequence: state.next_sequence(),
            sweep_id: self.sweep_id.clone(),
            incarnation: self.incarnation.clone(),
            observed_at_ns: now,
            revision: None,
            outcome,
            closure,
            plan: SweepPlanCountsV2 {
                cells,
                trials: as_u32(planned),
            },
            counts: SweepOutcomeCountsV2 {
                completed: as_u32(completed),
                failed: as_u32(failed),
                cancelled: as_u32(cancelled),
                not_run: as_u32(not_run),
            },
            // The sweep view carries no result-reference fact, so the host
            // publishes none rather than minting references.
            results: Vec::new(),
        }));
        self.server.note_sweep_finished();
    }
}

/// One declared service-level filter, mapped onto the contract's shape.
fn declared_sla_filter(filter: &ConfigSlaFilter) -> SlaFilter {
    SlaFilter {
        tag: filter.metric_tag.clone(),
        stat: filter.stat.clone(),
        op: filter.op.clone(),
        threshold: filter.threshold,
    }
}

/// Every statistic a successful terminal's summary carries, under the
/// projection's flat `"<metric>.<stat>"` tag convention
/// (`request_latency.p99`). The summary retains finite values only, and the
/// projection drops any non-finite value again at the fold.
fn headline_values(summary: &RunSummaryObservation) -> BTreeMap<String, f64> {
    summary
        .metrics
        .iter()
        .flat_map(|(metric, observation)| {
            observation
                .stats
                .iter()
                .map(|(stat, value)| (format!("{metric}.{}", stat.as_str()), *value))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Thin access to the actual local sweep publisher and its live server.
#[cfg(feature = "test-util")]
pub mod integration_support;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_binding_and_disabled_runtime_need_no_listener() {
        assert!(!child_binds_per_run_server(true));
        assert!(child_binds_per_run_server(false));
        assert!(
            SweepLivePublisher::start(None, "0123456789ab")
                .expect("no runtime")
                .is_none()
        );
        assert!(
            SweepLivePublisher::start(Some(&Runtime::default()), "0123456789ab")
                .expect("no api port")
                .is_none()
        );
    }

    /// The served sweep id and the producer incarnation draw no entropy: each
    /// is a pure function of the invocation's run identity, keeps the
    /// benchmark-id shape under its marker, differs from the other and from
    /// the run id itself, and changes with the run identity, which every
    /// invocation resolves fresh.
    #[test]
    fn sweep_tokens_are_derived_from_the_invocation_run_identity() {
        let run = "0123456789ab";
        let sweep = derived_sweep_token("sweep", SWEEP_ID_CONTEXT, run);
        let incarnation = derived_sweep_token("host", SWEEP_INCARNATION_CONTEXT, run);
        for (token, marker) in [(&sweep, "sweep-"), (&incarnation, "host-")] {
            let hex = token
                .strip_prefix(marker)
                .unwrap_or_else(|| panic!("{token} keeps its {marker} marker"));
            assert_eq!(hex.len(), 12, "{token}");
            assert!(
                hex.bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
                "{token}"
            );
            assert_ne!(hex, run, "a token is not the run id itself");
        }
        assert_eq!(sweep, derived_sweep_token("sweep", SWEEP_ID_CONTEXT, run));
        assert_ne!(
            sweep.strip_prefix("sweep-"),
            incarnation.strip_prefix("host-"),
            "the served id and the incarnation are independent tokens"
        );
        assert_ne!(
            sweep,
            derived_sweep_token("sweep", SWEEP_ID_CONTEXT, "ba9876543210"),
            "another invocation serves another sweep id"
        );
        assert_eq!(
            sweep_identity(&sweep).id,
            sweep,
            "the token is URL-safe as is"
        );
    }
}
