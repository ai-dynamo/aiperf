// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The session runner: one agent session over the trial's request plane.
//!
//! The shape is fixed: open the guard, run the `AgentRunner`,
//! close the guard, close the trajectory sink, return the `AgentOutcome`. A
//! guard-close error becomes `HarnessFault{RetireAccounting}` and a sink-close
//! error becomes `HarnessFault{TrajectoryWrite}`. Under eval there are no
//! phases, so a turn-0 refusal cannot be transient admission: it is
//! `HarnessFault{UnexpectedRefusal}`.
//!
//! Delegated children run on the same plane ([`ChildSessionPlane`]): each is
//! a DAG-child request-plane session (lineage plus `TurnAccounting::DagChild`)
//! that writes into the trial's one trajectory sink; only the root closes
//! the sink.

use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use bytes::Bytes;
use serde_json::{Map, Value};

use async_trait::async_trait;

use crate::kernel::agent::history::ChatHistory;
use aiperf_core::cpython_compat::repr::value_is_truthy;
use aiperf_core::endpoints::EndpointRegistry;
use aiperf_core::model::agent::spec::AgentProgram;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::HarnessFaultCode;
use aiperf_core::model::agent::trajectory::AgentHeader;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_results::agent::observe::TrajectoryRecordObserver;
use aiperf_workloads::agent::action::ModelCall;
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use aiperf_workloads::agent::state::AgentStateMachine;
use aiperf_workloads::timing::phase::SessionEnd;
use {
    crate::kernel::agent::delegation::ChildSession,
    crate::kernel::agent::delegation::ChildSessions,
    crate::kernel::agent::delegation::run_child_session,
};
use {crate::kernel::agent::model::ModelCallOutcome, crate::kernel::agent::model::ModelClient};
use {crate::kernel::agent::runner::AgentRunResult, crate::kernel::agent::runner::AgentRunner};
use {
    crate::kernel::agent::trajectory::TrajectoryStore,
    aiperf_workloads::agent::trajectory::TrajectorySink,
};
use {
    aiperf_workloads::agent::cancel::SessionCancel, aiperf_workloads::agent::cancel::SessionMode,
};

use crate::phase::agent::plane::TrialRequestPlane;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_workloads::scheduling::scheduled::ScheduledRuntime;
use aiperf_workloads::scheduling::session::SessionLineage;
use {
    crate::phase::agent::client::ModelCallTarget, crate::phase::agent::client::ScheduledModelClient,
};

/// One eval task bound to its trial's endpoint profile.
///
/// Tasks are instruction-only: no environment binding is carried.
#[derive(Clone, Debug)]
pub struct AgentTask {
    /// Stable task identity (the run directory's `<task>` segment).
    pub task_id: String,
    /// The task instruction (the user prompt).
    pub instruction: String,
    /// The trial's prepared endpoint binding.
    pub endpoint: PreparedEndpointReference,
}

/// One session's inputs. The spec is the resolved preset; the cancel pair is
/// the eval construction (`stop = abort.child()`).
pub struct AgentSessionRequest<'a> {
    /// The resolved agent program and limits.
    pub spec: Arc<AgentSpec>,
    /// The task being attempted.
    pub task: &'a AgentTask,
    /// The session's tool dispatcher, when the preset names external tools.
    pub tools: Option<Rc<dyn ToolDispatcher>>,
    /// The session's cancellation pair.
    pub cancel: SessionCancel,
    /// Native allowance admission; absence retains foreground measurement-clock limits.
    pub allowance: Option<aiperf_workloads::agent::allowance::SessionAllowance>,
    /// Host-selected writer metadata, independent of the trajectory payload mode.
    pub trajectory_metadata:
        Option<Box<dyn aiperf_workloads::agent::trajectory::TrajectoryMetadataConsumer>>,
}

/// The profile-side envelope facts the per-session override tail is resolved
/// from. Retained by the plane at open so the agent request's envelope fields
/// equal a dataset request's on the same profile (except `messages` and the
/// agent-owned `tools`). The `aiperf profile` agent workload builds
/// it from the run's validated default endpoint profile.
#[derive(Clone)]
pub struct SessionEnvelope {
    /// Authored endpoint framing used in both request body and dispatch policy.
    pub streaming: bool,
    /// Responses backend policy retained across local listener routing.
    pub uses_codex_instructions: bool,
    /// Exact secret provenance shared with root and delegated agent replies.
    pub secret_values: aiperf_core::model::exchange::redact::SecretValues,
    /// The prepared endpoint's request headers, sent with every model call.
    pub request_headers: aiperf_core::model::exchange::headers::HeaderList,
    /// Effective wire model.
    pub model: String,
    /// The profile's max-tokens field spelling (`max_tokens` vs
    /// `max_completion_tokens`), mirroring the endpoint formatter.
    pub use_legacy_max_tokens: bool,
    /// The formatter's continuous-usage flag (`per_chunk_usage &&
    /// use_server_token_count`); `include_usage` itself rides on every
    /// streaming chat request, so only the continuous half is profile state.
    pub continuous_usage: bool,
    /// The profile's endpoint extras, merged as the formatter merges them.
    pub extra: Option<Map<String, Value>>,
}

impl SessionEnvelope {
    /// The typed flag is the default; an authored `extra.stream` replaces it.
    /// The merged value uses the endpoint formatter's JSON truthiness.
    fn effective_streaming(&self) -> bool {
        self.extra
            .as_ref()
            .and_then(|extra| extra.get("stream"))
            .map_or(self.streaming, value_is_truthy)
    }

    /// The envelope facts of one validated endpoint profile under the
    /// effective wire `model`: the prepared endpoint's request headers (the
    /// authored headers plus the `api_key`-derived credential) and the
    /// effective raw configuration's body facts. The one projection both the
    /// eval trial plane and the `aiperf profile` agent workload use.
    pub fn from_endpoint_profile(
        profile: &ValidatedEndpointProfileV2,
        endpoints: &EndpointRegistry,
        model: String,
    ) -> anyhow::Result<Self> {
        let request_headers = profile.resolve_endpoint_headers(endpoints)?;
        let config = &profile.config;
        Ok(Self {
            streaming: config.streaming,
            uses_codex_instructions: profile.endpoint_id.as_str() == "responses"
                && aiperf_core::endpoints::ResponsesEndpoint::uses_codex_instructions(&config.urls),
            secret_values: config.secret_values(),
            request_headers,
            model,
            use_legacy_max_tokens: config.use_legacy_max_tokens,
            continuous_usage: config.per_chunk_usage && config.use_server_token_count,
            extra: config.extra.clone(),
        })
    }
}

/// Prints header names only: `request_headers` carries the endpoint
/// credential.
impl std::fmt::Debug for SessionEnvelope {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionEnvelope")
            .field(
                "request_header_names",
                &self.request_headers.keys().collect::<Vec<_>>(),
            )
            .field("model", &self.model)
            .field("use_legacy_max_tokens", &self.use_legacy_max_tokens)
            .field("continuous_usage", &self.continuous_usage)
            .field("extra", &self.extra)
            .finish()
    }
}

/// The per-trial session driver. Constructed over the trial's
/// [`TrialRequestPlane`] so eval names no runtime internals; it retains the
/// contract's runtime and trajectory store plus the plane's envelope facts.
pub struct AgentSessionRunner {
    runtime: Rc<ScheduledRuntime>,
    trajectories: Rc<TrajectoryStore>,
    envelope: SessionEnvelope,
    call_observer: Option<ModelCallObserver>,
    /// The trial's record tap (`aiperf_results::agent::observe`), shared with every
    /// delegated child through [`ChildSessionPlane`].
    record_observer: Option<TrajectoryRecordObserver>,
    output_custody: Option<std::fs::File>,
}

/// Sees every settled model call of a session and its delegated children,
/// after settlement and before the runner folds it. The original session path
/// distinguishes root observations from recovered child failures. The observer
/// cannot change the outcome and must return promptly.
pub type ModelCallObserver = Rc<dyn Fn(&AgentPath, &ModelCallOutcome)>;

/// A [`ModelClient`] that reports each settled call to an observer.
struct ObservedModelClient<'a> {
    inner: &'a dyn ModelClient,
    observer: &'a ModelCallObserver,
    path: AgentPath,
}

#[async_trait(?Send)]
impl ModelClient for ObservedModelClient<'_> {
    fn set_deadline(&self, deadline: Option<aiperf_core::clock::ClockDeadline>) {
        self.inner.set_deadline(deadline);
    }

    fn set_allowance_clock(&self, clock: Rc<dyn aiperf_core::clock::Clock>) {
        self.inner.set_allowance_clock(clock);
    }

    fn allowance_admitted_ns(&self) -> Option<i64> {
        self.inner.allowance_admitted_ns()
    }

    fn set_retry_policy(&self, policy: aiperf_core::model::agent::spec::ModelRetryPolicy) {
        self.inner.set_retry_policy(policy);
    }

    async fn call(&self, call: &ModelCall, history: &ChatHistory) -> ModelCallOutcome {
        let outcome = self.inner.call(call, history).await;
        (self.observer)(&self.path, &outcome);
        outcome
    }
}

impl AgentSessionRunner {
    /// Compose the session runner over the trial's opened plane.
    pub fn new(plane: &TrialRequestPlane, trajectories: Rc<TrajectoryStore>) -> Self {
        Self {
            runtime: plane.runtime().clone(),
            trajectories,
            envelope: plane.session_envelope().clone(),
            call_observer: None,
            record_observer: None,
            output_custody: None,
        }
    }

    /// Bind original output custody; trajectory creation never reopens its label.
    #[must_use]
    pub fn with_output_custody(mut self, directory: std::fs::File) -> Self {
        self.output_custody = Some(directory);
        self
    }

    /// Report every settled model call (root and delegated children) to
    /// `observer`.
    #[must_use]
    pub fn with_call_observer(mut self, observer: ModelCallObserver) -> Self {
        self.call_observer = Some(observer);
        self
    }

    /// Observe every trajectory record (root and delegated children) with its
    /// final trial-wide `seq`, synchronously as the runner's fold applies
    /// it — including each session's `Started`. Presentation only: the
    /// observer is infallible, I/O-free and projection-only by contract, and
    /// can never fail the run.
    #[must_use]
    pub fn with_record_observer(mut self, observer: TrajectoryRecordObserver) -> Self {
        self.record_observer = Some(observer);
        self
    }

    /// Compose the session runner over a phase's runtime (the `aiperf profile`
    /// construction): the runtime is the per-phase scheduled runtime every
    /// session of the phase shares, and the envelope facts come from the run's
    /// validated default endpoint profile.
    pub fn over_phase_runtime(
        runtime: Rc<ScheduledRuntime>,
        trajectories: Rc<TrajectoryStore>,
        envelope: SessionEnvelope,
    ) -> Self {
        Self {
            runtime,
            trajectories,
            envelope,
            call_observer: None,
            record_observer: None,
            output_custody: None,
        }
    }

    /// Run one agent session to its terminal state and close every guard.
    ///
    /// `trial_dir` is the trial's existing no-follow output directory; the
    /// trajectory writer creates its files inside it (create-new).
    ///
    /// The result is [`AgentRunResult`]: `Stopped` carries the terminal
    /// outcome. A turn-0 refusal maps by the session's
    /// [`SessionMode`](aiperf_workloads::agent::cancel::SessionMode): under eval it is
    /// `HarnessFault{UnexpectedRefusal}` (no stop limits exist to make it
    /// transient); under `aiperf profile` it surfaces as `NotStarted`, and the
    /// workload owns the slot release and the admission recheck.
    pub async fn run(&self, request: AgentSessionRequest<'_>, trial_dir: &Path) -> AgentRunResult {
        let is_profile = request.cancel.mode == SessionMode::Profile;
        let spec = request.spec;
        let clock = self.runtime.clock();
        let guard = match self.runtime.open_session(spec.limits.model_calls) {
            Ok(guard) => guard,
            Err(error) => {
                self.runtime.record_fatal_error(anyhow::anyhow!(error));
                return AgentRunResult::Stopped(AgentOutcome {
                    stop: AgentStopReason::HarnessFault {
                        code: HarnessFaultCode::UnexpectedRefusal,
                    },
                    ledger: Default::default(),
                    counters: Default::default(),
                    trajectory: None,
                    submit_call: None,
                    child_fault: None,
                });
            }
        };
        let session_id = guard.id().to_owned();
        let allowance = request.allowance.unwrap_or_else(|| {
            aiperf_workloads::agent::allowance::SessionAllowance::start(clock.clone())
        });
        let started_at_ns = clock.now_ns();

        // Resolve the per-session envelope tail once (the
        // ScheduledModelClient serializes the overrides once per session). A
        // resolution failure is the spec's tool catalog failing to serialize —
        // the same defect the runner maps to `UnsupportedTool`.
        let override_inner = match resolve_override_inner(&self.envelope, &spec) {
            Ok(bytes) => bytes,
            Err(error) => {
                tracing::warn!(error = %error, "the session's envelope tail failed to resolve");
                return self
                    .finish_unstarted(guard, HarnessFaultCode::UnsupportedTool)
                    .await;
            }
        };
        let opened = match &self.output_custody {
            Some(directory) => {
                self.trajectories
                    .open_at(
                        directory,
                        spec.trajectory,
                        self.envelope.secret_values.clone(),
                        request.trajectory_metadata,
                    )
                    .await
            }
            None => {
                self.trajectories
                    .open(
                        trial_dir,
                        spec.trajectory,
                        self.envelope.secret_values.clone(),
                        request.trajectory_metadata,
                    )
                    .await
            }
        };
        let sink = match opened {
            Ok(sink) => sink,
            Err(error) => {
                tracing::warn!(error = %error, "the trial's trajectory sink failed to open");
                return self
                    .finish_unstarted(guard, HarnessFaultCode::TrajectoryWrite)
                    .await;
            }
        };

        // Chat's typed flag is the default; `extra.stream` can replace the body
        // member. Responses/Messages lowering forces `stream: true`, so retain
        // their typed framing.
        let streaming = if request.task.endpoint.endpoint_id.as_str() == "chat" {
            self.envelope.effective_streaming()
        } else {
            self.envelope.streaming
        };
        let target = Rc::new(ModelCallTarget {
            streaming,
            uses_codex_instructions: self.envelope.uses_codex_instructions,
            secret_values: self.envelope.secret_values.clone(),
            endpoint: request.task.endpoint.clone(),
            request_headers: self.envelope.request_headers.clone(),
            override_inner,
        });
        let result = {
            let children = ChildSessionPlane {
                runtime: self.runtime.clone(),
                target: target.clone(),
                tools: request.tools.as_deref(),
                sink: sink.clone(),
                root_session_id: session_id.clone(),
                call_observer: self.call_observer.as_ref(),
                record_observer: self.record_observer.as_ref(),
                persistence: self.trajectories.persistence_scope(),
            };
            let client = ScheduledModelClient::new(
                self.runtime.clone(),
                &guard,
                request.cancel.clone(),
                target,
                spec.limits.max_response_bytes,
                spec.limits.max_response_bytes,
                spec.limits.max_tool_calls_per_turn,
            )
            .with_persistence_scope(children.persistence.clone());
            let (machine, started) = AgentStateMachine::open(
                spec.clone(),
                AgentHeader {
                    session_id,
                    path: AgentPath::root(),
                    started_at_ns,
                    definition_digest: spec.definition_digest.clone(),
                    parent_call: None,
                },
            );
            // The runner emits the Started record itself (its run drives the
            // freshly opened machine including seq 0), so the header record is
            // only folded into the machine here.
            let _ = started;
            let observed_client;
            let client: &dyn ModelClient = match &self.call_observer {
                Some(observer) => {
                    observed_client = ObservedModelClient {
                        inner: &client,
                        observer,
                        path: AgentPath::root(),
                    };
                    &observed_client
                }
                None => &client,
            };
            let runner = AgentRunner::new(
                clock,
                client,
                request.tools.as_deref(),
                sink.clone(),
                request.cancel,
            )
            .with_allowance(allowance)
            .with_children(&children)
            .with_persistence_scope(children.persistence.clone())
            .with_record_observer(self.record_observer.clone());
            runner.run(machine).await
        };

        let mut outcome = match result {
            AgentRunResult::Stopped(outcome) => outcome,
            AgentRunResult::NotStarted { refusal } => {
                // Turn zero was refused before the session began. Both guards
                // still close: `open_session` already bracketed the session as
                // phase branch work, so the guard's close (a no-op retirement
                // at the counters — nothing was issued) is what releases the
                // bracket, and the sink close still acks the partial trial
                // log (Started plus the planned call).
                let mut outcome = AgentOutcome {
                    stop: AgentStopReason::HarnessFault {
                        code: HarnessFaultCode::UnexpectedRefusal,
                    },
                    ledger: Default::default(),
                    counters: Default::default(),
                    trajectory: None,
                    submit_call: None,
                    // Turn zero refused: no child ever ran.
                    child_fault: None,
                };
                let mut has_close_fault = false;
                if let Err(error) = guard.close(SessionEnd::Finished).await {
                    tracing::warn!(error = %error, "the refused session's guard close failed");
                    outcome.stop = AgentStopReason::HarnessFault {
                        code: HarnessFaultCode::RetireAccounting,
                    };
                    has_close_fault = true;
                }
                match sink.close().await {
                    Ok(reference) => outcome.trajectory = Some(reference),
                    Err(error) => {
                        tracing::warn!(error = %error, "the refused session's trajectory sink failed to close");
                        outcome.stop = AgentStopReason::HarnessFault {
                            code: HarnessFaultCode::TrajectoryWrite,
                        };
                        outcome.trajectory = None;
                        has_close_fault = true;
                    }
                }
                if is_profile && !has_close_fault {
                    // Under `aiperf profile` a turn-0 refusal is transient
                    // admission: the workload releases the session slot and
                    // re-checks `can_issue(false)`; it stops admitting only
                    // when `can_issue(false)` turns false. The refusal itself
                    // is never a fault; a failed guard or sink close is, and
                    // falls through as the harness fault it is.
                    return AgentRunResult::NotStarted { refusal };
                }
                // Under eval this cannot be transient admission (no stop
                // limits, no issuance gate, no phase observer), so it is a
                // harness fault.
                return AgentRunResult::Stopped(outcome);
            }
        };

        if let Err(error) = guard.close(session_end(&outcome.stop)).await {
            tracing::warn!(error = %error, "the session guard's close failed at retirement");
            outcome.stop = AgentStopReason::HarnessFault {
                code: HarnessFaultCode::RetireAccounting,
            };
        }
        match sink.close().await {
            Ok(reference) => outcome.trajectory = Some(reference),
            Err(error) => {
                tracing::warn!(error = %error, "the trial's trajectory sink failed to close");
                outcome.stop = AgentStopReason::HarnessFault {
                    code: HarnessFaultCode::TrajectoryWrite,
                };
                outcome.trajectory = None;
            }
        }
        AgentRunResult::Stopped(outcome)
    }

    /// Close out a session that could not start its runner (envelope
    /// resolution or trajectory-open failure): no turn was issued, so the
    /// guard's retirement is a no-op at every owner.
    async fn finish_unstarted(
        &self,
        guard: aiperf_workloads::scheduling::session::SessionGuard,
        fault: HarnessFaultCode,
    ) -> AgentRunResult {
        // Nothing was issued; `Finished` records the truthful end and the
        // retirement is a no-op at the counters.
        if let Err(error) = guard.close(SessionEnd::Finished).await {
            tracing::warn!(error = %error, "the unstarted session's guard close failed");
        }
        AgentRunResult::Stopped(AgentOutcome {
            stop: AgentStopReason::HarnessFault { code: fault },
            ledger: Default::default(),
            counters: Default::default(),
            trajectory: None,
            submit_call: None,
            // The session never started: no child ever ran.
            child_fault: None,
        })
    }
}

/// The request-plane end a session's stop closes its guard with.
fn session_end(stop: &AgentStopReason) -> SessionEnd {
    match stop {
        AgentStopReason::Cancelled { .. } => SessionEnd::Cancelled,
        _ => SessionEnd::Finished,
    }
}

/// Runs one trial's delegated children over its request plane.
///
/// Each child is a DAG-child session on the trial's runtime
/// ([`ScheduledRuntime::open_child_session`]) whose lineage names its parent
/// and the trial's root session. Children share the root's endpoint, tool
/// dispatcher and trajectory sink, and its per-session override tail: a child
/// runs the root's program (same sampling and tool catalog), so the tail's
/// bytes are identical, while its capture and history budgets come from its
/// own carved limits. The plane is itself every child's child runner, so
/// nested delegation recurses through it.
struct ChildSessionPlane<'a> {
    runtime: Rc<ScheduledRuntime>,
    /// The root's call target: children call the same endpoint, with the same
    /// headers and envelope tail.
    target: Rc<ModelCallTarget>,
    tools: Option<&'a dyn ToolDispatcher>,
    sink: Rc<TrajectorySink>,
    root_session_id: String,
    call_observer: Option<&'a ModelCallObserver>,
    /// The trial's record tap: threaded into every child's runner, so the
    /// child's records are observed on the trial's shared sequence.
    record_observer: Option<&'a TrajectoryRecordObserver>,
    /// The trial's persistence-provenance scope: a child of a cut-observing
    /// session is marked dependent before any of its requests are issued.
    persistence: Option<aiperf_core::model::exchange::redact::PersistenceSecrets>,
}

#[async_trait(?Send)]
impl ChildSessions for ChildSessionPlane<'_> {
    async fn run_child(&self, child: ChildSession) -> AgentOutcome {
        let guard = match self.runtime.open_child_session(
            child.spec.limits.model_calls,
            SessionLineage {
                parent_correlation_id: child.parent_session_id.clone(),
                root_correlation_id: self.root_session_id.clone(),
                agent_depth: u32::try_from(child.path.depth()).unwrap_or(u32::MAX),
            },
        ) {
            Ok(guard) => guard,
            Err(error) => {
                self.runtime.record_fatal_error(anyhow::anyhow!(error));
                return AgentOutcome {
                    stop: AgentStopReason::HarnessFault {
                        code: HarnessFaultCode::UnexpectedRefusal,
                    },
                    ledger: Default::default(),
                    counters: Default::default(),
                    trajectory: None,
                    submit_call: None,
                    child_fault: None,
                };
            }
        };
        let session_id = guard.id().to_owned();
        // A child issued by a cut-observing (or already dependent) session is
        // marked dependent before any of its own requests exist: its delegated
        // instruction postdates the cut, so its captures are labelled
        // uncertainty rather than proven clean. A scope fault fails closed.
        if let Some(scope) = &self.persistence {
            let dependent = match scope.session_withheld(&child.parent_session_id) {
                Ok(dependent) => dependent,
                Err(_) => {
                    return AgentOutcome {
                        stop: AgentStopReason::HarnessFault {
                            code: HarnessFaultCode::TrajectoryWrite,
                        },
                        ledger: Default::default(),
                        counters: Default::default(),
                        trajectory: None,
                        submit_call: None,
                        child_fault: None,
                    };
                }
            };
            if dependent && scope.withhold_session(&session_id).is_err() {
                return AgentOutcome {
                    stop: AgentStopReason::HarnessFault {
                        code: HarnessFaultCode::TrajectoryWrite,
                    },
                    ledger: Default::default(),
                    counters: Default::default(),
                    trajectory: None,
                    submit_call: None,
                    child_fault: None,
                };
            }
        }
        let mut outcome = {
            let client = ScheduledModelClient::new(
                self.runtime.clone(),
                &guard,
                child.cancel.clone(),
                self.target.clone(),
                child.spec.limits.max_response_bytes,
                child.spec.limits.max_response_bytes,
                child.spec.limits.max_tool_calls_per_turn,
            )
            .with_persistence_scope(self.persistence.clone());
            let observed_client;
            let client: &dyn ModelClient = match self.call_observer {
                Some(observer) => {
                    observed_client = ObservedModelClient {
                        inner: &client,
                        observer,
                        path: child.path.clone(),
                    };
                    &observed_client
                }
                None => &client,
            };
            run_child_session(
                self.runtime.clock(),
                client,
                self.tools,
                self.sink.clone(),
                self,
                child,
                session_id,
                self.persistence.clone(),
                self.record_observer.cloned(),
            )
            .await
        };
        if let Err(error) = guard.close(session_end(&outcome.stop)).await {
            tracing::warn!(error = %error, "a delegated child's guard close failed at retirement");
            outcome.stop = AgentStopReason::HarnessFault {
                code: HarnessFaultCode::RetireAccounting,
            };
        }
        outcome
    }
}

/// Extras the tail writes outside the override map: `messages` rides the
/// history wires and `tools` is appended at the byte level below, so an
/// authored extra naming either produces a literal duplicate key on the wire
/// (the override map's insert is last-wins, which is why the remaining
/// tail-owned keys cannot collide here). Refused at this shared constructor
/// so direct consumers inherit it; the `aiperf.eval/1` DTO additionally
/// refuses the rest of the tail-owned envelope keys (`model`, `stream`,
/// `stream_options`, both max-tokens spellings, `temperature`) to keep its
/// envelope-equality claim exact.
pub const BYTE_SPLICED_PROFILE_EXTRA_KEYS: &[&str] = &["messages", "tools"];

/// Resolve the per-session override tail: the envelope fields a dataset
/// request on the same profile would carry (`model`, `stream`,
/// `stream_options`, the sampling fields and the endpoint extras) plus the
/// agent-owned `tools`, minus `messages` (the history wires). Insertion order
/// mirrors the chat formatter's reserved fields; the `tools` array is appended
/// last so its parameter schemas splice verbatim (see below).
fn resolve_override_inner(envelope: &SessionEnvelope, spec: &AgentSpec) -> anyhow::Result<Bytes> {
    let mut overrides = Overrides::new();
    overrides.set_model(envelope.model.clone());
    overrides.set_stream(envelope.streaming);
    if let Some(max_tokens) = spec.sampling.max_output_tokens {
        overrides.set_max_tokens(
            if envelope.use_legacy_max_tokens {
                "max_tokens"
            } else {
                "max_completion_tokens"
            },
            max_tokens,
        );
    }
    if let Some(temperature) = spec.sampling.temperature {
        overrides.insert("temperature", Value::from(temperature));
    }
    // The wire's merged `stream` value decides usage negotiation, not the typed
    // `envelope.streaming` bool: the extras below can author a `stream`
    // override, and the value that ships is what a server sees. A profile extra
    // therefore wins here exactly as it wins in the override map.
    let effective_streaming = envelope.effective_streaming();
    if let Some(extra) = &envelope.extra {
        for (key, value) in extra {
            if !effective_streaming && key == "stream_options" {
                continue;
            }
            anyhow::ensure!(
                !BYTE_SPLICED_PROFILE_EXTRA_KEYS.contains(&key.as_str()),
                "profile extra key {key:?} is byte-spliced by the session tail itself"
            );
            overrides.insert(key.clone(), value.clone());
        }
    }
    // Mirror the chat formatter's `ensure_openai_stream_usage`: every
    // streaming chat request carries `stream_options.include_usage: true`; an
    // authored `stream_options` from the profile extras is preserved
    // (or_insert semantics), and `continuous_usage_stats` rides along only
    // when the profile opts into per-chunk server token counts. A
    // non-streaming request omits `stream_options` entirely, including authored
    // extras.
    if effective_streaming {
        match envelope
            .extra
            .as_ref()
            .and_then(|extra| extra.get("stream_options"))
        {
            Some(Value::Object(authored)) => {
                let mut stream_options = authored.clone();
                stream_options
                    .entry("include_usage")
                    .or_insert(Value::Bool(true));
                if envelope.continuous_usage {
                    stream_options
                        .entry("continuous_usage_stats")
                        .or_insert(Value::Bool(true));
                }
                overrides.insert("stream_options", Value::Object(stream_options));
            }
            // A non-null, non-object authored `stream_options` passes through
            // unchanged; null is treated as absent, exactly as the formatter's
            // `Some(Value::Null) | None` arm does.
            Some(Value::Null) | None => {
                let mut stream_options = Map::new();
                stream_options.insert("include_usage".into(), Value::Bool(true));
                if envelope.continuous_usage {
                    stream_options.insert("continuous_usage_stats".into(), Value::Bool(true));
                }
                overrides.insert("stream_options", Value::Object(stream_options));
            }
            Some(_) => {}
        }
    }
    let mut inner = overrides.inner_bytes()?;
    // The `tools` array is appended at the byte level: the override map is
    // `serde_json::Value`-keyed, which cannot honor the verbatim parameter
    // splice, so the one serializer — `aiperf_core::model::agent::request_wire` (the
    // trajectory blob's owner, shared with byte-level reconstruction) —
    // produces the array and only its field name is written here.
    let AgentProgram::ToolLoop(program) = &spec.program;
    let tools = aiperf_core::model::agent::request_wire::tools_wire(&program.tools)?;
    if !inner.is_empty() {
        inner.push(b',');
    }
    inner.extend_from_slice(b"\"tools\":");
    inner.extend_from_slice(&tools);
    Ok(Bytes::from(inner))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> Arc<AgentSpec> {
        aiperf_workloads::agent::presets::echo_spec(4, "task").expect("the echo spec resolves")
    }

    fn envelope(extra: Option<Map<String, Value>>, continuous_usage: bool) -> SessionEnvelope {
        SessionEnvelope {
            streaming: true,
            uses_codex_instructions: false,
            secret_values: Default::default(),
            request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            model: "m".into(),
            use_legacy_max_tokens: false,
            continuous_usage,
            extra,
        }
    }

    /// The override tail parsed as a whole object (the appended `tools` bytes
    /// are valid JSON, so the tail closes into one object).
    fn override_object(envelope: &SessionEnvelope, spec: &AgentSpec) -> Map<String, Value> {
        let inner = resolve_override_inner(envelope, spec).expect("override inner resolves");
        let wrapped = format!("{{{}}}", String::from_utf8_lossy(&inner));
        let Value::Object(object) = serde_json::from_str(&wrapped).expect("the tail parses") else {
            panic!("an object");
        };
        object
    }

    #[test]
    fn sampling_server_defaults_and_legacy_spelling() {
        for use_legacy in [false, true] {
            for temperature in [None, Some(0.0)] {
                for cap in [None, Some(128)] {
                    let mut spec = spec();
                    Arc::make_mut(&mut spec).sampling =
                        aiperf_core::model::agent::spec::SamplingSpec {
                            temperature,
                            max_output_tokens: cap,
                        };
                    let mut envelope = envelope(None, false);
                    envelope.use_legacy_max_tokens = use_legacy;
                    let object = override_object(&envelope, &spec);
                    assert_eq!(
                        object.get("temperature"),
                        temperature.map(Value::from).as_ref()
                    );
                    let key = if use_legacy {
                        "max_tokens"
                    } else {
                        "max_completion_tokens"
                    };
                    let other = if use_legacy {
                        "max_completion_tokens"
                    } else {
                        "max_tokens"
                    };
                    assert_eq!(object.get(key), cap.map(Value::from).as_ref());
                    assert!(!object.contains_key(other));
                }
            }
        }
    }

    #[test]
    fn stream_options_mirrors_the_formatter_default() {
        // The chat formatter adds `stream_options.include_usage` to every
        // streaming chat request; the agent tail must carry the same field or
        // the envelope-equality property breaks.
        let object = override_object(&envelope(None, false), &spec());
        assert_eq!(
            object["stream_options"],
            serde_json::json!({"include_usage": true})
        );
        let continuous = override_object(&envelope(None, true), &spec());
        assert_eq!(
            continuous["stream_options"],
            serde_json::json!({"include_usage": true, "continuous_usage_stats": true})
        );
    }

    #[test]
    fn authored_stream_options_is_preserved() {
        // or_insert semantics: an authored `include_usage: false` wins, and a
        // non-object authored value passes through unchanged.
        let mut extra = Map::new();
        extra.insert(
            "stream_options".into(),
            serde_json::json!({"include_usage": false, "authored": 1}),
        );
        let object = override_object(&envelope(Some(extra), true), &spec());
        assert_eq!(
            object["stream_options"],
            serde_json::json!({"include_usage": false, "authored": 1, "continuous_usage_stats": true})
        );
        let mut non_object = Map::new();
        non_object.insert("stream_options".into(), Value::Bool(false));
        let object = override_object(&envelope(Some(non_object), true), &spec());
        assert_eq!(object["stream_options"], Value::Bool(false));
        // Null is treated as absent, exactly as the formatter's
        // `Some(Value::Null) | None` arm does.
        let mut null_extra = Map::new();
        null_extra.insert("stream_options".into(), Value::Null);
        let object = override_object(&envelope(Some(null_extra), false), &spec());
        assert_eq!(
            object["stream_options"],
            serde_json::json!({"include_usage": true})
        );
    }

    /// The wire's merged `stream` value decides usage negotiation, exactly as
    /// the chat formatter's `ensure_openai_stream_usage` does. A profile extra
    /// may author `stream: false` after the envelope's typed bool, so gating on
    /// `envelope.streaming` alone would put `stream_options.include_usage` on a
    /// non-streaming wire.
    #[test]
    fn an_authored_non_streaming_override_suppresses_usage_negotiation() {
        let mut extra = Map::new();
        extra.insert("stream".into(), Value::Bool(false));
        extra.insert("stream_options".into(), Value::Null);
        let object = override_object(&envelope(Some(extra), true), &spec());
        assert_eq!(object["stream"], Value::Bool(false));
        assert!(
            !object.contains_key("stream_options"),
            "a non-streaming request omits stream_options entirely: {object:?}"
        );
    }

    /// The mirror case: an authored `stream: true` on a non-streaming envelope
    /// makes the wire streaming, so the author's `stream_options` must survive
    /// the merge and keep its explicit `include_usage` (or_insert semantics).
    /// Gating on `envelope.streaming` dropped the author's keys here.
    #[test]
    fn an_authored_streaming_override_keeps_authored_stream_options() {
        let mut extra = Map::new();
        extra.insert("stream".into(), Value::Bool(true));
        extra.insert(
            "stream_options".into(),
            serde_json::json!({"include_usage": false, "authored": 1}),
        );
        let mut envelope = envelope(Some(extra), false);
        envelope.streaming = false;
        let object = override_object(&envelope, &spec());
        assert_eq!(object["stream"], Value::Bool(true));
        assert_eq!(
            object["stream_options"],
            serde_json::json!({"include_usage": false, "authored": 1})
        );
    }

    /// The formatter applies Python truthiness to authored JSON `stream`
    /// values, not just literal booleans; the merged framing helper must retain
    /// that external behavior when it also drives dispatch.
    #[test]
    fn authored_truthy_stream_values_mirror_the_formatter() {
        for stream in [
            serde_json::json!(1),
            serde_json::json!("yes"),
            serde_json::json!([0]),
        ] {
            let mut extra = Map::new();
            extra.insert("stream".into(), stream.clone());
            let mut envelope = envelope(Some(extra), false);
            envelope.streaming = false;
            let object = override_object(&envelope, &spec());
            assert_eq!(object["stream"], stream);
            assert_eq!(
                object["stream_options"],
                serde_json::json!({"include_usage": true})
            );
        }
    }

    /// A non-streaming request omits `stream_options` even when the profile
    /// authors one.
    #[test]
    fn authored_stream_options_are_omitted_on_a_non_streaming_wire() {
        let mut extra = Map::new();
        extra.insert(
            "stream_options".into(),
            serde_json::json!({"include_usage": false, "authored": 1}),
        );
        let mut envelope = envelope(Some(extra), false);
        envelope.streaming = false;
        let object = override_object(&envelope, &spec());
        assert_eq!(object["stream"], Value::Bool(false));
        assert!(!object.contains_key("stream_options"));
    }

    /// `messages`/`tools` extras would duplicate keys the tail writes outside
    /// the override map (history wires; the byte-level `tools` splice), so the
    /// shared constructor refuses them — direct consumers inherit the
    /// refusal without the eval DTO.
    #[test]
    fn byte_spliced_extra_keys_are_refused() {
        for key in BYTE_SPLICED_PROFILE_EXTRA_KEYS {
            let mut extra = Map::new();
            extra.insert((*key).into(), Value::Null);
            let result = resolve_override_inner(&envelope(Some(extra), false), &spec());
            assert!(
                result.is_err(),
                "an authored {key:?} extra must be refused at the constructor"
            );
        }
        // A benign extra still rides through.
        let mut extra = Map::new();
        extra.insert("custom_key".into(), Value::from("custom_value"));
        let object = override_object(&envelope(Some(extra), false), &spec());
        assert_eq!(object["custom_key"], Value::from("custom_value"));
    }

    /// A dispatcher whose turns never run (the refusing gate fires first).
    struct NeverDispatches;

    #[async_trait::async_trait(?Send)]
    impl aiperf_workloads::scheduling::scheduled::TurnDispatcher for NeverDispatches {
        async fn dispatch_turn(
            &self,
            _turn: aiperf_core::dispatch::turn::TurnToSend,
            _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
            _on_first_token: &dyn Fn(i64),
        ) -> anyhow::Result<aiperf_core::model::exchange::measure::TurnDispatchOutcome> {
            panic!("a refused turn never dispatches")
        }
    }

    /// A gate that refuses every issue.
    struct RefuseAll;

    impl aiperf_workloads::scheduling::scheduled::IssuanceGate for RefuseAll {
        fn can_issue(&self) -> bool {
            false
        }
    }

    /// The NotStarted arm, driven through the real session runner: a turn-0
    /// refusal under eval is `HarnessFault{UnexpectedRefusal}`, and the sink
    /// close still acks the partial trial log (the trajectory reference
    /// attaches to the outcome).
    #[tokio::test(flavor = "current_thread")]
    async fn not_started_is_unexpected_refusal_and_the_partial_log_is_acked() {
        let clock: Rc<dyn aiperf_core::clock::Clock> =
            aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
        let (metadata, playback) = super::super::playback::capture_native_playback(clock.now_ns());
        let collector = Rc::new(aiperf_core::dispatch::observer::CollectorObserver::new(
            true,
        ));
        let native_metrics = Rc::new(
            aiperf_results::metrics::observer::NativeMetricsObserver::new(
                clock.clone(),
                0,
                aiperf_core::model::metrics::MetricsConfig::default(),
            ),
        );
        let observer: Rc<dyn aiperf_core::model::exchange::dispatch::RequestObserver> =
            Rc::new(aiperf_core::dispatch::observer::ObserverTee::new(vec![
                collector.clone(),
                native_metrics.clone(),
            ]));
        let runtime = ScheduledRuntime::new(
            clock,
            0,
            Rc::new(NeverDispatches),
            aiperf_workloads::timing::StopConfig::default(),
            true,
            collector,
            native_metrics,
            observer,
            Some(Rc::new(RefuseAll)),
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let runner = AgentSessionRunner {
            runtime,
            trajectories: Rc::new(crate::kernel::agent::trajectory::TrajectoryStore::new()),
            envelope: envelope(None, false),
            call_observer: None,
            record_observer: None,
            output_custody: None,
        };
        let spec =
            aiperf_workloads::agent::presets::echo_spec(4, "task").expect("the echo spec resolves");
        let task = AgentTask {
            task_id: "instruction".to_owned(),
            instruction: "task".to_owned(),
            endpoint: aiperf_core::model::exchange::credit::PreparedEndpointReference {
                key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                endpoint_id: aiperf_core::registry::registry_id::RegistryId::new("chat")
                    .expect("a valid endpoint id"),
            },
        };
        let dir = tempfile::tempdir().expect("attempt dir");
        let tools =
            aiperf_workloads::agent::presets::EchoToolDispatcher::new(Bytes::from_static(b"{}"));
        let outcome = tokio::task::LocalSet::new()
            .run_until(runner.run(
                AgentSessionRequest {
                    trajectory_metadata: Some(metadata),
                    spec,
                    task: &task,
                    tools: Some(Rc::new(tools)),
                    cancel: aiperf_workloads::agent::cancel::SessionCancel::eval(),
                    allowance: None,
                },
                dir.path(),
            ))
            .await;
        let AgentRunResult::Stopped(outcome) = outcome else {
            panic!("eval mode maps a turn-0 refusal to the harness fault outcome");
        };
        assert_eq!(
            outcome.stop,
            AgentStopReason::HarnessFault {
                code: HarnessFaultCode::UnexpectedRefusal
            },
            "a turn-0 refusal under eval is the harness fault"
        );
        assert!(
            outcome.trajectory.is_some(),
            "the sink close acks the partial attempt log (Started + the planned call)"
        );
        let capture = playback.close(outcome.trajectory.as_ref()).await.unwrap();
        let capture = capture
            .finalize(
                runner.runtime.clock().now_ns(),
                aiperf_results::playback::bundle::PlaybackOutcomeAxes {
                    result_state: "failed".to_owned(),
                    integrity_state: "invalid_runtime".to_owned(),
                    comparability: false,
                },
                "unexpected_refusal",
            )
            .unwrap();
        assert_eq!(capture.events().len(), 4);
        assert!(
            capture.events().iter().all(|event| matches!(
                event.detail,
                aiperf_results::playback::bundle::EventDetail::ExecutionStarted { .. }
                    | aiperf_results::playback::bundle::EventDetail::AgentDecision(_)
                    | aiperf_results::playback::bundle::EventDetail::ExecutionTerminal { .. }
            )),
            "a refused native call invents no model/tool/verifier completion"
        );
    }
}
