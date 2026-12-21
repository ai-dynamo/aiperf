// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scheduled-family conformance behind the passive seam, using a scripted engine.

use std::collections::BTreeMap;
use std::rc::Rc;

use aiperf_core::dispatch::turn::{RuntimeSessionBackend, SampledSession, TurnBuildOptions};
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::headers::HeaderList;
use aiperf_core::model::exchange::transport::ResponseCapture;
use aiperf_core::protocol::protocol_dto::{
    AdaptiveControlVariableSpec, AdaptiveScaleSpec, AdaptiveSlaFilterSpec, AdaptiveStepPolicySpec,
    AdaptiveStrategyTypeSpec, ArrivalPattern, CancellationSpec, PhaseCommonSpec, PhaseRoleSpec,
    PhaseSpec, RampSpec, RampStrategySpec, RateSeriesPointSpec, RateSeriesSpec,
};
use aiperf_workloads::multiturn::{
    AuthoredTurn, AuthoredTurnStamp, ConversationSource, authored_turn,
};
use uuid::Uuid;

use crate::hosted::{
    ClientOutcome, EngineEvidence, EngineLedgerDigest, HostDisclosure, HostedWorkload,
    LedgerDigestBuilder, Observation, RequestId, SimInstant, StepInput, StepOutput, TerminalEcho,
    TerminalStatus, Usage,
};

fn instant(ns: i64) -> SimInstant {
    SimInstant::from_nanos(ns)
}

fn disclosure() -> HostDisclosure {
    HostDisclosure {
        label: "scripted scheduled engine".into(),
        facts: BTreeMap::new(),
    }
}

fn evidence() -> EngineEvidence {
    EngineEvidence {
        format: "test".into(),
        body: serde_json::json!({"opaque": true}),
    }
}

// ---------- authored phase builders ----------

fn common(name: &str, role: PhaseRoleSpec) -> PhaseCommonSpec {
    PhaseCommonSpec {
        name: name.into(),
        kind: Some(role),
        exclude_from_results: false,
        requests: None,
        sessions: None,
        sessions_from_dataset: false,
        duration: None,
        prefill_concurrency: None,
        grace_period: None,
        seamless: false,
        concurrency_ramp: None,
        prefill_ramp: None,
        rate_ramp: None,
        cancellation: None,
        adaptive_scale: None,
        agentic_cache_warmup_duration: None,
        warmup_requests_per_lane: None,
        agentic_warmup_grace_period: None,
        failed_request_threshold: None,
        rate_series: None,
    }
}

fn concurrency_phase(
    name: &str,
    role: PhaseRoleSpec,
    requests: u64,
    concurrency: usize,
) -> PhaseSpec {
    let mut common = common(name, role);
    common.requests = Some(requests);
    PhaseSpec::Concurrency {
        common,
        concurrency,
    }
}

fn duration_concurrency_phase(
    name: &str,
    role: PhaseRoleSpec,
    seconds: f64,
    concurrency: usize,
) -> PhaseSpec {
    let mut common = common(name, role);
    common.duration = Some(seconds);
    PhaseSpec::Concurrency {
        common,
        concurrency,
    }
}

fn ramp(duration: f64) -> RampSpec {
    RampSpec {
        duration,
        strategy: RampStrategySpec::Linear,
    }
}

fn rate_phase(
    kind: ArrivalPattern,
    name: &str,
    role: PhaseRoleSpec,
    rate: f64,
    requests: u64,
) -> PhaseSpec {
    let mut common = common(name, role);
    common.requests = Some(requests);
    match kind {
        ArrivalPattern::Constant => PhaseSpec::Constant {
            common,
            rate,
            concurrency: None,
        },
        ArrivalPattern::Poisson => PhaseSpec::Poisson {
            common,
            rate,
            concurrency: None,
        },
        ArrivalPattern::Gamma => PhaseSpec::Gamma {
            common,
            rate,
            smoothness: Some(0.5),
            concurrency: None,
        },
        ArrivalPattern::NeymanScott {
            cluster_size,
            cluster_span,
        } => PhaseSpec::NeymanScott {
            common,
            rate,
            cluster_size,
            cluster_span,
            concurrency: None,
        },
        ArrivalPattern::BartlettLewis {
            cluster_size,
            cluster_span,
        } => PhaseSpec::BartlettLewis {
            common,
            rate,
            cluster_size,
            cluster_span,
            concurrency: None,
        },
        ArrivalPattern::Cox {
            intensity_shape,
            intensity_interval,
        } => PhaseSpec::Cox {
            common,
            rate,
            intensity_shape,
            intensity_interval,
            concurrency: None,
        },
        ArrivalPattern::ConcurrencyBurst => panic!("concurrency uses its own builder"),
    }
}

fn user_centric_phase(
    name: &str,
    role: PhaseRoleSpec,
    rate: f64,
    users: usize,
    requests: u64,
) -> PhaseSpec {
    let mut common = common(name, role);
    common.requests = Some(requests);
    PhaseSpec::UserCentric {
        common,
        rate,
        users,
        concurrency: None,
    }
}

fn fixed_schedule_phase(name: &str, role: PhaseRoleSpec) -> PhaseSpec {
    PhaseSpec::FixedSchedule {
        common: common(name, role),
        auto_offset: true,
        start_offset: None,
        end_offset: None,
        concurrency: None,
    }
}

fn adaptive_concurrency_phase(seconds: f64) -> PhaseSpec {
    let mut common = common("profiling", PhaseRoleSpec::Profiling);
    common.duration = Some(seconds);
    common.adaptive_scale = Some(AdaptiveScaleSpec {
        control_variable: AdaptiveControlVariableSpec::Concurrency,
        minimum: serde_json::Number::from(1),
        maximum: serde_json::Number::from(8),
        assessment_period_seconds: 1.0,
        sustain_duration_seconds: 1.0,
        min_completed_requests: 1,
        strategy_type: AdaptiveStrategyTypeSpec::RampUntilFail,
        step_policy: AdaptiveStepPolicySpec::SlaMargin,
        base_step: 1,
        max_step_multiplier: 1,
        step_percent: 0.0,
        sla_filters: vec![AdaptiveSlaFilterSpec {
            metric_tag: "request_latency".into(),
            stat: "p95".into(),
            op: "le".into(),
            threshold: 100.0,
        }],
    });
    PhaseSpec::Concurrency {
        common,
        concurrency: 8,
    }
}

// ---------- a synchronous deterministic conversation source ----------

#[derive(Clone)]
struct Template {
    id: String,
    turns: usize,
    timestamp_ms: Option<f64>,
}

fn simple_source(
    templates: usize,
    turns: usize,
    input_tokens: usize,
    output_tokens: usize,
    think_time_ms: Option<f64>,
) -> crate::hosted::scheduled::SourceFactory {
    between_sources(
        (0..templates.max(1))
            .map(|index| Template {
                id: format!("conversation-{index}"),
                turns: turns.max(1),
                timestamp_ms: None,
            })
            .collect(),
        input_tokens,
        output_tokens,
        think_time_ms,
    )
}

fn between_sources(
    templates: Vec<Template>,
    input_tokens: usize,
    output_tokens: usize,
    think_time_ms: Option<f64>,
) -> crate::hosted::scheduled::SourceFactory {
    std::sync::Arc::new(move |phase| {
        Box::new(SimpleSource::new(
            templates.clone(),
            input_tokens,
            output_tokens,
            think_time_ms,
            phase as u64,
        ))
    })
}

fn fixed_source(
    entries: &[(&str, f64)],
    input_tokens: usize,
    output_tokens: usize,
) -> crate::hosted::scheduled::SourceFactory {
    between_sources(
        entries
            .iter()
            .map(|(id, timestamp)| Template {
                id: (*id).to_owned(),
                turns: 1,
                timestamp_ms: Some(*timestamp),
            })
            .collect(),
        input_tokens,
        output_tokens,
        None,
    )
}

fn fixed_source_n(
    entries: usize,
    spacing_ms: f64,
    input_tokens: usize,
    output_tokens: usize,
) -> crate::hosted::scheduled::SourceFactory {
    between_sources(
        (0..entries)
            .map(|index| Template {
                id: format!("entry-{index}"),
                turns: 1,
                timestamp_ms: Some(index as f64 * spacing_ms),
            })
            .collect(),
        input_tokens,
        output_tokens,
        None,
    )
}

#[derive(Clone, Debug)]
struct PresetFixtureIdentity {
    scope: aiperf_core::dispatch::identity::IdentityScope,
    seen: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
}

struct SimpleSource {
    /// Direct fixture use is LocalDeclared; hosted composition supplies RunWide.
    identity: Option<PresetFixtureIdentity>,
    seen: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
    templates: Vec<Template>,
    input_tokens: usize,
    output_tokens: usize,
    think_time_ms: Option<f64>,
    next_session: std::cell::Cell<usize>,
    metadata: Vec<aiperf_workloads::dataset::model::ConversationMetadata>,
    /// Identity of this source instance, so two phases never mint the same
    /// session or request identity.
    generation: u64,
}

impl SimpleSource {
    fn new(
        templates: Vec<Template>,
        input_tokens: usize,
        output_tokens: usize,
        think_time_ms: Option<f64>,
        generation: u64,
    ) -> Self {
        let metadata = templates
            .iter()
            .map(
                |template| aiperf_workloads::dataset::model::ConversationMetadata {
                    conversation_id: template.id.clone().into(),
                    turns: (0..template.turns)
                        .map(|turn| aiperf_workloads::dataset::model::TurnMetadata {
                            timestamp_ms: (turn == 0).then_some(template.timestamp_ms).flatten(),
                            delay_ms: (turn > 0).then_some(think_time_ms.unwrap_or(0.0)),
                            trace_hash_ids: None,
                            input_tokens: None,
                            branch_ids: Default::default(),
                            has_forks: false,
                            prerequisites: Default::default(),
                            audio_duration_seconds: None,
                            source_kind: None,
                            replay_source: None,
                        })
                        .collect::<Vec<_>>()
                        .into(),
                    context_mode: None,
                    accuracy: None,
                    dag: None,
                },
            )
            .collect();
        Self {
            identity: None,
            seen: None,
            templates,
            input_tokens,
            output_tokens,
            think_time_ms,
            next_session: std::cell::Cell::new(0),
            metadata,
            generation,
        }
    }

    fn session(&self, template: &Template, x_correlation_id: String) -> SampledSession {
        SampledSession {
            conversation_id: template.id.clone(),
            x_correlation_id,
            backend: Rc::new(SimpleBackend {
                identity: self.identity.clone(),
                turns: template.turns,
                input_tokens: self.input_tokens,
                output_tokens: self.output_tokens,
                think_time_ms: self.think_time_ms,
                timestamp_ms: template.timestamp_ms,
            }),
        }
    }
}

impl ConversationSource for SimpleSource {
    // Preset fixture ids remain byte-exact, but every new emission is admitted
    // into the body's shared mint: RunWide is checked custody, not new minting.
    fn configure_identity(
        &mut self,
        seed: u64,
        phase_scope: &str,
        mint: Rc<std::cell::RefCell<aiperf_core::dispatch::identity::IdentityMint>>,
    ) -> Result<
        aiperf_workloads::multiturn::IdentityBasis,
        aiperf_workloads::multiturn::IdentityConfigRequired,
    > {
        self.identity = Some(PresetFixtureIdentity {
            scope: aiperf_core::dispatch::identity::IdentityScope {
                seed,
                phase: phase_scope.into(),
                lane: self.generation,
                mint,
            },
            seen: self.seen.clone(),
        });
        Ok(aiperf_workloads::multiturn::IdentityBasis::RunWide)
    }

    fn identity_basis(&self) -> Option<aiperf_workloads::multiturn::IdentityBasis> {
        // Direct fixture consumers have fixed preset ids and no hosted body.
        Some(if self.identity.is_some() {
            aiperf_workloads::multiturn::IdentityBasis::RunWide
        } else {
            aiperf_workloads::multiturn::IdentityBasis::LocalDeclared
        })
    }

    fn identity_seed(&self) -> u64 {
        self.identity.as_ref().map_or(0, |id| id.scope.seed)
    }
    fn identity_phase_scope(&self) -> &str {
        self.identity
            .as_ref()
            .map_or("fixture-local", |id| id.scope.phase.as_str())
    }
    fn identity_mint(
        &self,
    ) -> Option<Rc<std::cell::RefCell<aiperf_core::dispatch::identity::IdentityMint>>> {
        self.identity.as_ref().map(|id| id.scope.mint.clone())
    }

    fn conversations(
        &self,
    ) -> Box<
        dyn ExactSizeIterator<Item = &aiperf_workloads::dataset::model::ConversationMetadata> + '_,
    > {
        Box::new(self.metadata.iter())
    }

    fn next(&mut self, x_correlation_id: Option<String>) -> anyhow::Result<SampledSession> {
        let session = self.next_session.get();
        self.next_session.set(session + 1);
        let template = &self.templates[session % self.templates.len()];
        Ok(self.session(
            template,
            x_correlation_id.unwrap_or_else(|| format!("session-{}-{session}", self.generation)),
        ))
    }

    fn session_for(
        &self,
        conversation_id: &str,
        x_correlation_id: String,
    ) -> anyhow::Result<SampledSession> {
        let template = self
            .templates
            .iter()
            .find(|template| template.id == conversation_id)
            .ok_or_else(|| anyhow::anyhow!("unknown conversation {conversation_id:?}"))?;
        Ok(self.session(template, format!("{}-{x_correlation_id}", self.generation)))
    }
}

#[derive(Debug)]
struct SimpleBackend {
    identity: Option<PresetFixtureIdentity>,
    turns: usize,
    input_tokens: usize,
    output_tokens: usize,
    think_time_ms: Option<f64>,
    timestamp_ms: Option<f64>,
}

impl RuntimeSessionBackend for SimpleBackend {
    fn available_turns(&self) -> usize {
        self.turns
    }

    fn reformat_current_turn(
        &self,
        turn: &mut aiperf_core::dispatch::turn::TurnToSend,
        options: TurnBuildOptions,
    ) -> anyhow::Result<()> {
        turn.credit_phase = options.phase;
        Ok(())
    }

    fn build_first_turn(
        &self,
        owner: &SampledSession,
        _max_turns: Option<usize>,
        options: TurnBuildOptions,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::TurnToSend> {
        self.build_turn_at(owner, 0, None, options)
    }

    fn build_turn_at(
        &self,
        owner: &SampledSession,
        start_index: usize,
        _max_turns: Option<usize>,
        options: TurnBuildOptions,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::TurnToSend> {
        let id = options
            .request_id
            .unwrap_or_else(|| deterministic_uuid(&owner.x_correlation_id, start_index));
        if options.request_id.is_none()
            && let Some(identity) = &self.identity
        {
            identity.scope.mint.borrow_mut().admit_existing(
                id,
                aiperf_core::dispatch::identity::IdentityKind::Request,
                identity
                    .scope
                    .coordinate(&owner.x_correlation_id, 0, 0, start_index as u64, 0),
            )?;
            if let Some(seen) = &identity.seen {
                seen.fetch_max(
                    identity.scope.mint.borrow().len(),
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
        }
        let mut turn = authored_turn(
            AuthoredTurnStamp {
                session_id: owner.conversation_id.clone(),
                correlation_id: owner.x_correlation_id.clone(),
                turn_index: start_index,
                planned_turns: self.turns,
                is_owner_managed: false,
            },
            AuthoredTurn {
                endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
                    PreparedEndpointReference {
                        key: EndpointKey::from_index(0),
                        endpoint_id: aiperf_core::registry::registry_id::RegistryId::new("chat")
                            .expect("chat endpoint id"),
                    },
                ),
                request_body: None,
                request_headers: HeaderList::new(),
                effective_model: Some("model".into()),
                input_length: self.input_tokens,
                max_output_tokens: self.output_tokens,
                is_streaming: false,
                response_capture: ResponseCapture::Auto,
            },
            options.phase,
            id,
        );
        turn.timestamp_ms = (start_index == 0).then_some(self.timestamp_ms).flatten();
        turn.delay_ms = (start_index > 0).then_some(self.think_time_ms.unwrap_or(0.0));
        Ok(turn)
    }

    fn next_metadata(
        &self,
        _turn_index: usize,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::TurnMetadata> {
        Ok(aiperf_core::dispatch::turn::TurnMetadata::untimed(
            "turn",
            self.input_tokens,
            self.output_tokens,
        ))
    }

    fn build_next_turn(
        &self,
        owner: &SampledSession,
        current: &aiperf_core::dispatch::turn::TurnToSend,
        _response: aiperf_core::dispatch::turn::PreparedTurnResponse,
        options: TurnBuildOptions,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::TurnToSend> {
        self.build_turn_at(owner, current.turn_index + 1, None, options)
    }

    fn build_next_turn_at(
        &self,
        owner: &SampledSession,
        index: usize,
        _num_turns: usize,
        _response: aiperf_core::dispatch::turn::PreparedTurnResponse,
        options: TurnBuildOptions,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::TurnToSend> {
        self.build_turn_at(owner, index, None, options)
    }
}

fn deterministic_uuid(session: &str, turn: usize) -> Uuid {
    let mut hasher = blake3::Hasher::new();
    hasher.update(session.as_bytes());
    hasher.update(&(turn as u64).to_le_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0_u8; 16];
    bytes.copy_from_slice(&digest.as_bytes()[..16]);
    Uuid::from_bytes(bytes)
}

// ---------- the scripted engine ----------

/// Engine behaviour shared by every scheduled test.
#[derive(Clone, Copy)]
struct Script {
    /// Base latency added at the submission instant.
    latency_ns: i64,
    /// Additional latency per request already in flight.
    latency_per_live_ns: i64,
    /// Divisor placing the output tokens inside the request lifetime.
    first_token_divisor: i64,
    /// Complete engine reply IDs by submission ordinal.
    reply_tokens: fn(u64) -> Vec<u32>,
    /// Terminal status by submission ordinal.
    status: fn(u64) -> TerminalStatus,
    /// When set, cancels are acknowledged with a terminal; otherwise dropped.
    drop_cancels: bool,
}

impl Script {
    fn fixed(latency: i64) -> Self {
        Self {
            latency_ns: latency,
            latency_per_live_ns: 0,
            first_token_divisor: 1,
            reply_tokens: |_| vec![7],
            status: |_| TerminalStatus::Completed,
            drop_cancels: false,
        }
    }

    fn status(mut self, status: fn(u64) -> TerminalStatus) -> Self {
        self.status = status;
        self
    }
}

struct LiveRequest {
    arrival: i64,
    input_tokens: u32,
    due: i64,
    first_due: i64,
    first_done: bool,
    status: TerminalStatus,
    sequence: u64,
}

#[derive(Default)]
struct Trace {
    /// Raw request/session coordinates observed at the public submission seam.
    identities: Vec<(RequestId, String, u32)>,
    /// Submission instants, in issue order.
    submitted_at: Vec<i64>,
    /// Simultaneous in-flight requests sampled after every admission/return.
    live_at: Vec<(i64, usize)>,
    /// Requests admitted but still awaiting their first token, sampled likewise.
    prefill_at: Vec<(i64, usize)>,
    /// Maximum simultaneous in-flight requests.
    max_live: usize,
    /// Maximum requests admitted but still awaiting their first token.
    max_prefill_live: usize,
    /// Cancels AIPerf emitted.
    cancels: usize,
    /// Arrival and cancel instants paired by the fake engine's live id.
    canceled_arrivals: Vec<(i64, i64)>,
    /// Terminal statuses the engine produced, in completion order.
    terminals: Vec<TerminalStatus>,
}

impl Trace {
    fn sample(&mut self, now: i64, live: usize, prefill: usize) {
        self.max_live = self.max_live.max(live);
        self.max_prefill_live = self.max_prefill_live.max(prefill);
        self.live_at.push((now, live));
        self.prefill_at.push((now, prefill));
    }

    fn max_live_between(&self, start: i64, end: i64) -> usize {
        self.live_at
            .iter()
            .filter(|(at, _)| *at >= start && *at < end)
            .map(|(_, live)| *live)
            .max()
            .unwrap_or(0)
    }

    fn max_prefill_between(&self, start: i64, end: i64) -> usize {
        self.prefill_at
            .iter()
            .filter(|(at, _)| *at >= start && *at < end)
            .map(|(_, live)| *live)
            .max()
            .unwrap_or(0)
    }
}

struct FakeEngine {
    script: Script,
    live: BTreeMap<RequestId, LiveRequest>,
    ledger: LedgerDigestBuilder,
    next_sequence: u64,
    trace: Trace,
}

impl FakeEngine {
    fn new(script: Script) -> Self {
        Self {
            script,
            live: BTreeMap::new(),
            ledger: LedgerDigestBuilder::new(),
            next_sequence: 0,
            trace: Trace::default(),
        }
    }

    fn apply(&mut self, now: i64, output: crate::hosted::StepOutput) -> Vec<Observation> {
        let mut facts = Vec::new();
        let had_cancels = !output.cancels.is_empty();
        for id in output.cancels {
            self.trace.cancels += 1;
            if !self.script.drop_cancels
                && let Some(request) = self.live.remove(&id)
            {
                self.trace.canceled_arrivals.push((request.arrival, now));
                facts.push(self.terminal(id, now, &request, TerminalStatus::Canceled));
                self.trace.terminals.push(TerminalStatus::Canceled);
            }
        }
        for submit in output.submits {
            let session = submit.session.as_ref().expect("scheduled request session");
            self.trace.identities.push((
                submit.id,
                session.key.as_str().to_owned(),
                session.position,
            ));
            let sequence = self.next_sequence;
            self.next_sequence += 1;
            let live = self.live.len();
            self.trace.max_live = self.trace.max_live.max(live + 1);
            let arrival = now;
            let latency = self.script.latency_ns + self.script.latency_per_live_ns * live as i64;
            let due = arrival + latency;
            let first_due = arrival + (due - arrival) / self.script.first_token_divisor.max(1);
            let status = (self.script.status)(sequence);
            self.trace.submitted_at.push(arrival);
            assert!(
                self.live
                    .insert(
                        submit.id,
                        LiveRequest {
                            arrival,
                            input_tokens: submit.prompt.ids.len() as u32,
                            due,
                            first_due,
                            first_done: false,
                            status,
                            sequence,
                        },
                    )
                    .is_none()
            );
            facts.push(Observation::Admitted {
                id: submit.id,
                at: instant(arrival),
                reused_tokens: 0,
            });
            let prefill_live = self
                .live
                .values()
                .filter(|request| !request.first_done)
                .count();
            self.trace.sample(now, self.live.len(), prefill_live);
        }
        if had_cancels {
            let prefill_live = self
                .live
                .values()
                .filter(|request| !request.first_done)
                .count();
            self.trace.sample(now, self.live.len(), prefill_live);
        }
        facts
    }

    fn next_due(&self) -> Option<i64> {
        self.live
            .values()
            .flat_map(|request| {
                let terminal = Some(request.due);
                let token = (!request.first_done).then_some(request.first_due);
                [terminal, token]
            })
            .flatten()
            .min()
    }

    fn complete_due(&mut self, now: i64) -> Vec<Observation> {
        let mut ready: Vec<_> = self
            .live
            .iter()
            .map(|(id, request)| (*id, request.sequence))
            .collect();
        ready.sort_unstable_by_key(|(_, sequence)| *sequence);
        let mut facts = Vec::new();
        // A token precedes the terminal for the same request.
        for (id, _) in &ready {
            let request = self.live.get_mut(id).expect("live request");
            if !request.first_done && request.first_due <= now {
                request.first_done = true;
                for token_id in (self.script.reply_tokens)(request.sequence) {
                    facts.push(Observation::Token {
                        id: *id,
                        at: instant(request.first_due),
                        token_id,
                    });
                }
            }
        }
        for (id, _) in ready {
            if self.live[&id].due > now {
                continue;
            }
            let request = self.live.remove(&id).expect("live request");
            let terminal = self.terminal(id, request.due, &request, request.status);
            self.trace.terminals.push(request.status);
            facts.push(terminal);
        }
        facts
    }

    fn terminal(
        &mut self,
        id: RequestId,
        at: i64,
        request: &LiveRequest,
        status: TerminalStatus,
    ) -> Observation {
        let output_tokens = if request.first_done {
            (self.script.reply_tokens)(request.sequence).len() as u32
        } else {
            0
        };
        self.ledger
            .record(id, status, instant(at), output_tokens)
            .expect("unique terminal");
        Observation::Terminal {
            id,
            at: instant(at),
            status,
            echo: TerminalEcho {
                arrival: instant(request.arrival),
                input_tokens: request.input_tokens,
            },
            usage: Usage::default(),
            cause: None,
        }
    }

    fn into_digest(self) -> (EngineLedgerDigest, Trace) {
        (self.ledger.finish(), self.trace)
    }
}

/// Drive a hosted workload at the scripted engine's pace until it finishes or
/// fails, returning either its report or its stamped failed run.
fn drive_scripted(
    mut work: HostedWorkload,
    script: Script,
) -> (
    Result<crate::hosted::WorkloadReport, crate::hosted::FailedRun>,
    Trace,
) {
    let mut engine = FakeEngine::new(script);
    let mut now = 0_i64;
    let mut output = work
        .start(
            instant(now),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .expect("start");
    let mut pending = engine.apply(now, zero_delay_host(output, &mut work));
    loop {
        if pending.is_empty() {
            if work.is_finished() {
                break;
            }
            let next = work.next_wakeup().expect("parked wakeup");
            let due = engine.next_due();
            let at = match (next, due) {
                (Some(next), Some(due)) => next.as_nanos().min(due),
                (Some(next), None) => next.as_nanos(),
                (None, Some(due)) => due,
                (None, None) => panic!("workload is parked with nothing outstanding"),
            };
            assert!(at >= now, "host time regressed");
            now = at;
            // Model the host's ordering: poll a participant timer at T,
            // apply its batch (cancels before submits), then settle engine
            // completions at T and poll the participant again. Settling the
            // engine first would let a completion defeat a deadline at T.
            if next.is_some_and(|timer| timer.as_nanos() == now) {
                match work.step(StepInput {
                    now: instant(now),
                    observations: &[],
                    halt: None,
                }) {
                    Ok(result) => {
                        output = result;
                        pending = engine.apply(now, zero_delay_host(output, &mut work));
                    }
                    Err(_) => break,
                }
                // Any cancel the timer emitted has now removed its request, so
                // a completion that lost the tie is no longer live.
                pending.extend(engine.complete_due(now));
                continue;
            }
            pending = engine.complete_due(now);
            if pending.is_empty() {
                match work.step(StepInput {
                    now: instant(now),
                    observations: &[],
                    halt: None,
                }) {
                    Ok(result) => {
                        output = result;
                        pending = engine.apply(now, zero_delay_host(output, &mut work));
                    }
                    Err(_) => break,
                }
            }
            continue;
        }
        match work.step(StepInput {
            now: instant(now),
            observations: &pending,
            halt: None,
        }) {
            Ok(result) => {
                output = result;
                pending.clear();
                pending = engine.apply(now, zero_delay_host(output, &mut work));
            }
            Err(_) => break,
        }
    }
    let (digest, trace) = engine.into_digest();
    (work.finish(digest, evidence()), trace)
}

fn run_scripted_with(
    work: HostedWorkload,
    script: Script,
) -> (crate::hosted::WorkloadReport, Trace) {
    match drive_scripted(work, script) {
        (Ok(report), trace) => (report, trace),
        (Err(failed), _) => panic!("unexpected failure: {:?}", failed.cause),
    }
}

fn run_scripted(work: HostedWorkload, script: Script) -> crate::hosted::WorkloadReport {
    run_scripted_with(work, script).0
}

/// A record row's exported phase columns: `phase`, `phase_index`,
/// `phase_name`, `phase_kind` and `profiling_index`, as the hosted report
/// serializes the observer's record.
fn phase_columns(row: &serde_json::Value) -> [serde_json::Value; 5] {
    let metrics = &row["metrics"];
    assert!(metrics.is_object(), "every request has a native row: {row}");
    [
        "phase",
        "phase_index",
        "phase_name",
        "phase_kind",
        "profiling_index",
    ]
    .map(|column| metrics[column].clone())
}

/// Expected [`phase_columns`] of a record exported by an authored phase.
fn authored_columns(
    phase: &str,
    phase_index: usize,
    name: &str,
    kind: &str,
    profiling_index: Option<usize>,
) -> [serde_json::Value; 5] {
    [
        serde_json::json!(phase),
        serde_json::json!(phase_index),
        serde_json::json!(name),
        serde_json::json!(kind),
        serde_json::json!(profiling_index),
    ]
}

/// The record labels a scheduled phase hands every request it issues.
fn record_phase(
    phase: aiperf_core::model::metrics::Phase,
    name: &str,
    phase_index: usize,
    profiling_index: Option<usize>,
) -> crate::hosted::executor::ScheduledRecordPhase {
    crate::hosted::executor::ScheduledRecordPhase {
        schedule_clock: None,
        phase,
        identity: Rc::new(aiperf_core::model::metrics::ingest::RecordPhaseIdentity {
            phase_index: Some(phase_index),
            phase_name: Some(name.into()),
            phase_kind: Some(name.to_owned().into()),
            profiling_index,
        }),
    }
}

#[test]
fn same_document_prepared_twice_with_seed_seven_repeats_raw_id_sequence() {
    let document = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://127.0.0.1:1}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 3}\n";
    let run = || {
        let prepared = crate::hosted::prepare(
            crate::hosted::AuthoredRun {
                config: crate::hosted::ConfigSource::Text(document),
                overrides: {
                    let mut value: aiperf_workloads::hosted::RunOverrides = Default::default();
                    value.random_seed = Some(7);
                    value
                },
            },
            &crate::hosted::HostEnvironment::default(),
        )
        .unwrap();
        let work = prepared.participant(disclosure()).unwrap();
        let (report, trace) = run_scripted_with(work, Script::fixed(ms(10)));
        assert_eq!(report.ledger().submitted, 3);
        assert_eq!(trace.identities.len(), 3);
        assert!(
            trace
                .identities
                .iter()
                .all(|(_, session, _)| uuid::Uuid::parse_str(session).is_ok())
        );
        trace.identities
    };
    let first = run();
    let second = run();
    assert_eq!(first, second);
    assert_eq!(
        first
            .iter()
            .map(|(id, _, _)| id)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        3
    );
    assert_eq!(
        first
            .iter()
            .map(|(_, session, _)| session)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        3
    );
}

#[test]
fn two_phases_claim_preset_ids_in_one_body_wide_mint() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let seen = Arc::new(AtomicUsize::new(0));
    let mut run = crate::hosted::scheduled::ScheduledRun::new(7);
    for generation in 0..2 {
        let observed = seen.clone();
        run = run.phase(
            concurrency_phase(
                if generation == 0 {
                    "warmup"
                } else {
                    "profiling"
                },
                if generation == 0 {
                    PhaseRoleSpec::Warmup
                } else {
                    PhaseRoleSpec::Profiling
                },
                1,
                1,
            ),
            std::sync::Arc::new(move |_| {
                let mut source = SimpleSource::new(
                    vec![Template {
                        id: "t".into(),
                        turns: 1,
                        timestamp_ms: None,
                    }],
                    2,
                    1,
                    None,
                    generation,
                );
                source.seen = Some(observed.clone());
                Box::new(source)
            }),
        );
    }
    let (_, trace) = run_scripted_with(
        run.participant(disclosure()).unwrap(),
        Script::fixed(ms(10)),
    );
    assert_eq!(trace.identities.len(), 2);
    assert_ne!(trace.identities[0].0, trace.identities[1].0);
    assert_eq!(
        seen.load(Ordering::Relaxed),
        2,
        "one shared seen-set covers both phases"
    );
}

fn artifact_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::current_dir()
        .expect("test working directory")
        .join("target")
        .join("embed-scheduled-tests")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn scheduled(
    name: &str,
    phases: Vec<(PhaseSpec, crate::hosted::scheduled::SourceFactory)>,
) -> HostedWorkload {
    phases
        .into_iter()
        .fold(
            crate::hosted::scheduled::ScheduledRun::new(7).artifact_dir(artifact_dir(name)),
            |run, (spec, source)| run.phase(spec, source),
        )
        .participant(disclosure())
        .expect("scheduled participant")
}

// ---------- tests ----------

#[test]
fn concurrency_phase_runs_through_the_seam() {
    let work = scheduled(
        "concurrency",
        vec![(
            concurrency_phase("profiling", PhaseRoleSpec::Profiling, 4, 2),
            simple_source(1, 1, 2, 1, None),
        )],
    );
    let report = run_scripted(work, Script::fixed(20_000_000));
    assert_eq!(report.ledger().by_status, [4, 0, 0, 0]);
    assert_eq!(report.ledger().submitted, 4);
    let simulation = report.simulation().expect("scheduled diagnostics");
    assert_eq!(simulation.phases.len(), 1);
    assert_eq!(simulation.phases[0].requests_sent, 4);
    assert_eq!(simulation.results.requests, 4);
    assert_eq!(simulation.results.by_status, [4, 0, 0, 0]);
}

fn ms(value: i64) -> i64 {
    value * 1_000_000
}

#[test]
fn constant_arrival_family_runs_on_the_follower_clock() {
    let work = scheduled(
        "constant",
        vec![(
            rate_phase(
                ArrivalPattern::Constant,
                "profiling",
                PhaseRoleSpec::Profiling,
                100.0,
                5,
            ),
            simple_source(1, 1, 2, 1, None),
        )],
    );
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(2)));
    assert_eq!(report.ledger().by_status, [5, 0, 0, 0]);
    assert_eq!(trace.submitted_at.len(), 5);
    for window in trace.submitted_at.windows(2) {
        assert_eq!(
            window[1] - window[0],
            ms(10),
            "a constant 100 qps arrival is an exact 10ms interval"
        );
    }
}

#[test]
fn poisson_arrival_family_runs_on_the_follower_clock() {
    let work = scheduled(
        "poisson",
        vec![(
            rate_phase(
                ArrivalPattern::Poisson,
                "profiling",
                PhaseRoleSpec::Profiling,
                50.0,
                6,
            ),
            simple_source(1, 1, 2, 1, None),
        )],
    );
    let report = run_scripted(work, Script::fixed(ms(2)));
    assert_eq!(report.ledger().by_status, [6, 0, 0, 0]);
}

#[test]
fn clustered_hosted_arrivals_match_the_seeded_interval_factory() {
    use aiperf_core::rng::{RngRoot, RuntimeRngBackend, with_runtime_rng_backend};
    use aiperf_workloads::adaptive::make_interval_generator;

    for (name, pattern) in [
        (
            "neyman_scott",
            ArrivalPattern::NeymanScott {
                cluster_size: 3.5,
                cluster_span: 0.75,
            },
        ),
        (
            "bartlett_lewis",
            ArrivalPattern::BartlettLewis {
                cluster_size: 4.5,
                cluster_span: 0.5,
            },
        ),
        (
            "cox",
            ArrivalPattern::Cox {
                intensity_shape: 0.5,
                intensity_interval: 0.125,
            },
        ),
    ] {
        let expected = with_runtime_rng_backend(RuntimeRngBackend::Python, || {
            let mut generator =
                make_interval_generator(pattern, Some(20.0), None, RngRoot::new(Some(7))).unwrap();
            let mut target = 0_i64;
            (0..12)
                .map(|_| {
                    target = target.saturating_add(generator.next_interval_ns());
                    target
                })
                .collect::<Vec<_>>()
        });
        let work = scheduled(
            name,
            vec![(
                rate_phase(pattern, "profiling", PhaseRoleSpec::Profiling, 20.0, 12),
                simple_source(1, 1, 2, 1, None),
            )],
        );
        let (report, trace) = run_scripted_with(work, Script::fixed(ms(2)));
        assert_eq!(report.ledger().by_status, [12, 0, 0, 0], "{name}");
        assert_eq!(
            trace.submitted_at, expected,
            "{name}: hosted routing must preserve the process parameters and run seed"
        );
    }
}

#[test]
fn gamma_arrival_family_runs_on_the_follower_clock() {
    let work = scheduled(
        "gamma",
        vec![(
            rate_phase(
                ArrivalPattern::Gamma,
                "profiling",
                PhaseRoleSpec::Profiling,
                50.0,
                6,
            ),
            simple_source(1, 1, 2, 1, None),
        )],
    );
    let report = run_scripted(work, Script::fixed(ms(2)));
    assert_eq!(report.ledger().by_status, [6, 0, 0, 0]);
}

#[test]
fn user_centric_family_runs_on_the_follower_clock() {
    let work = scheduled(
        "user_centric",
        vec![(
            user_centric_phase("profiling", PhaseRoleSpec::Profiling, 20.0, 2, 6),
            simple_source(1, 2, 2, 1, Some(0.0)),
        )],
    );
    let report = run_scripted(work, Script::fixed(ms(2)));
    assert_eq!(report.ledger().by_status, [6, 0, 0, 0]);
    assert_eq!(
        report.simulation().expect("diagnostics").phases[0].requests_sent,
        6
    );
}

#[test]
fn fixed_schedule_family_replays_authored_timestamps() {
    let work = scheduled(
        "fixed_schedule",
        vec![(
            fixed_schedule_phase("profiling", PhaseRoleSpec::Profiling),
            fixed_source(&[("a", 0.0), ("b", 10.0), ("c", 20.0), ("d", 30.0)], 2, 1),
        )],
    );
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(2)));
    assert_eq!(report.ledger().by_status, [4, 0, 0, 0]);
    assert_eq!(
        trace.submitted_at,
        vec![0, ms(10), ms(20), ms(30)],
        "a fixed schedule replays each authored timestamp from the origin"
    );
}

#[test]
fn fixed_schedule_expects_every_authored_turn_not_each_root() {
    // Two roots carrying two and three turns: the phase's request bound is the
    // trace's authored turn count, not one request per schedule entry. An
    // entries-based bound freezes sending after the first turns and turns the
    // remaining continuations into dispatch errors.
    let work = scheduled(
        "fixed_schedule_turns",
        vec![(
            fixed_schedule_phase("profiling", PhaseRoleSpec::Profiling),
            between_sources(
                vec![
                    Template {
                        id: "a".to_owned(),
                        turns: 2,
                        timestamp_ms: Some(0.0),
                    },
                    Template {
                        id: "b".to_owned(),
                        turns: 3,
                        timestamp_ms: Some(10.0),
                    },
                ],
                2,
                1,
                Some(0.0),
            ),
        )],
    );
    let (report, _trace) = run_scripted_with(work, Script::fixed(ms(2)));
    assert_eq!(
        report.ledger().by_status,
        [5, 0, 0, 0],
        "every authored turn of every scheduled root is issued"
    );
    assert_eq!(
        report.simulation().expect("diagnostics").phases[0].requests_sent,
        5
    );
}

#[test]
fn warmup_requests_are_ledgered_but_absent_from_results() {
    let work = scheduled(
        "warmup_profiling",
        vec![
            (
                concurrency_phase("warmup", PhaseRoleSpec::Warmup, 2, 1),
                simple_source(1, 1, 2, 1, None),
            ),
            (
                concurrency_phase("profiling", PhaseRoleSpec::Profiling, 3, 1),
                simple_source(1, 1, 2, 1, None),
            ),
        ],
    );
    let report = run_scripted(work, Script::fixed(ms(2)));
    assert_eq!(report.ledger().by_status, [5, 0, 0, 0]);
    let simulation = report.simulation().expect("diagnostics");
    assert_eq!(simulation.phases.len(), 2);
    assert_eq!(simulation.phases[0].role, crate::hosted::PhaseRole::Warmup);
    assert_eq!(
        simulation.phases[1].role,
        crate::hosted::PhaseRole::Profiling
    );
    assert_eq!(simulation.results.requests, 3);
    assert_eq!(simulation.results.by_status, [3, 0, 0, 0]);
}

#[test]
fn exclude_from_results_phase_stays_in_the_ledger() {
    let mut phase = concurrency_phase("profiling", PhaseRoleSpec::Profiling, 4, 2);
    phase.common_mut().exclude_from_results = true;
    let work = scheduled("excluded", vec![(phase, simple_source(1, 1, 2, 1, None))]);
    let report = run_scripted(work, Script::fixed(ms(2)));
    assert_eq!(report.ledger().submitted, 4);
    assert_eq!(report.ledger().by_status, [4, 0, 0, 0]);
    let simulation = report.simulation().expect("diagnostics");
    assert!(simulation.phases[0].exclude_from_results);
    assert_eq!(
        simulation.phases[0].role,
        crate::hosted::PhaseRole::Profiling,
        "an excluded profiling phase keeps its authored role"
    );
    assert_eq!(
        simulation.results.requests, 0,
        "an excluded phase's requests are absent from results, not the ledger"
    );
    let records = report.to_json()["records"].as_array().unwrap().clone();
    assert_eq!(records.len(), 4);
    assert!(
        records.iter().all(|record| record["in_results"] == false),
        "every excluded record is flagged out of results"
    );
}

#[test]
fn seamless_phase_pair_loses_and_duplicates_nothing() {
    let mut profiling = concurrency_phase("profiling", PhaseRoleSpec::Profiling, 4, 1);
    // Config v2 authors the handoff on the successor; the predecessor's
    // outbound handoff is derived from it.
    profiling.common_mut().seamless = true;
    let work = scheduled(
        "seamless",
        vec![
            (
                concurrency_phase("warmup", PhaseRoleSpec::Warmup, 4, 1),
                simple_source(1, 1, 2, 1, None),
            ),
            (profiling, simple_source(1, 1, 2, 1, None)),
        ],
    );
    // The warmup's four long requests are still in flight when profiling
    // starts and drains; nothing may be lost or duplicated across the handoff.
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(2)));
    let simulation = report.simulation().expect("diagnostics");
    assert!(simulation.phases[0].seamless);
    assert!(!simulation.phases[1].seamless);
    assert_eq!(simulation.phases[0].requests_sent, 4);
    assert_eq!(simulation.phases[1].requests_sent, 4);
    assert_eq!(report.ledger().submitted, 8);
    assert_eq!(report.ledger().by_status, [8, 0, 0, 0]);
    assert_eq!(trace.terminals.len(), 8);
    assert_eq!(simulation.results.requests, 4);
}

/// The hosted report exports each scheduled request's observer record as is,
/// so the record must carry the phase columns the live capture stamps. The
/// warmup's requests are still in flight when the seamless profiling phase
/// issues, and each keeps the phase that issued it.
#[test]
fn scheduled_rows_carry_the_live_phase_identity_across_a_seamless_handoff() {
    let mut warmup = concurrency_phase("warmup", PhaseRoleSpec::Warmup, 4, 1);
    warmup.common_mut().exclude_from_results = true;
    let mut profiling = concurrency_phase("profiling", PhaseRoleSpec::Profiling, 4, 1);
    profiling.common_mut().seamless = true;
    let work = scheduled(
        "seamless_phase_identity",
        vec![
            (warmup, simple_source(1, 1, 2, 1, None)),
            (profiling, simple_source(1, 1, 2, 1, None)),
        ],
    );
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(2)));
    let simulation = report.simulation().expect("diagnostics");
    assert_eq!(simulation.phases[0].requests_sent, 4);
    assert_eq!(simulation.phases[1].requests_sent, 4);
    assert_eq!(trace.identities.len(), 8);
    let json = report.to_json();
    let records = json["records"].as_array().unwrap();
    assert_eq!(records.len(), 8);
    let warmup = authored_columns("warmup", 0, "warmup", "warmup", None);
    let profiling = authored_columns("profiling", 1, "profiling", "profiling", Some(0));
    // The warmup issues all four of its requests before its successor starts.
    for (position, (id, _, _)) in trace.identities.iter().enumerate() {
        let wire_id = serde_json::json!(id.as_uuid_bytes());
        let row = records
            .iter()
            .find(|row| row["id"] == wire_id)
            .unwrap_or_else(|| panic!("no row for {id:?}"));
        let (expected, in_results) = if position < 4 {
            (&warmup, false)
        } else {
            (&profiling, true)
        };
        assert_eq!(&phase_columns(row), expected, "{row}");
        assert_eq!(row["in_results"], in_results, "{row}");
    }
}

/// A profiling phase excluded from results keeps its profiling phase and
/// kind but, as in live execution, takes no profiling index.
#[test]
fn excluded_profiling_rows_carry_no_profiling_index() {
    let mut phase = concurrency_phase("profiling", PhaseRoleSpec::Profiling, 2, 1);
    phase.common_mut().exclude_from_results = true;
    let work = scheduled(
        "excluded_phase_identity",
        vec![(phase, simple_source(1, 1, 2, 1, None))],
    );
    let report = run_scripted(work, Script::fixed(ms(2)));
    let records = report.to_json()["records"].as_array().unwrap().clone();
    assert_eq!(records.len(), 2);
    for row in &records {
        assert_eq!(
            phase_columns(row),
            authored_columns("profiling", 0, "profiling", "profiling", None),
            "{row}"
        );
    }
}

/// An origin map that does not cover every scheduled phase is a composition
/// defect, refused before any request issues.
#[test]
fn a_short_authored_origin_map_is_refused() {
    let mut work = crate::hosted::scheduled::ScheduledRun::new(7)
        .artifact_dir(artifact_dir("short_origin_map"))
        .authored_phase_indices(vec![Some(0)])
        .phase(
            concurrency_phase("profiling", PhaseRoleSpec::Profiling, 1, 1),
            simple_source(1, 1, 2, 1, None),
        )
        .phase(
            concurrency_phase("profiling", PhaseRoleSpec::Profiling, 1, 1),
            simple_source(1, 1, 2, 1, None),
        )
        .participant(disclosure())
        .expect("scheduled participant");
    let error = match work.start(
        instant(0),
        aiperf_results::metrics::native_report_observer_factory(),
        aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
    ) {
        Err(error) => error,
        Ok(output) => panic!(
            "a short origin map started with {} submissions",
            output.submits.len()
        ),
    };
    assert!(
        matches!(&error, crate::hosted::EmbedError::Lowering(_))
            && format!("{error:?}")
                .contains("the authored-origin map has 1 entries for 2 scheduled phases"),
        "{error:?}"
    );
}

#[test]
fn session_stop_caps_sessions_and_completes_after_terminals() {
    let mut phase = concurrency_phase("profiling", PhaseRoleSpec::Profiling, 0, 4);
    phase.common_mut().requests = None;
    phase.common_mut().sessions = Some(2.into());
    let work = scheduled(
        "session_stop",
        vec![(phase, simple_source(1, 3, 2, 1, Some(0.0)))],
    );
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(200)));
    let simulation = report.simulation().expect("diagnostics");
    assert_eq!(
        simulation.phases[0].sessions_started, 2,
        "a session stop admits exactly the authored session count"
    );
    assert_eq!(simulation.phases[0].requests_sent, 6);
    assert_eq!(
        simulation.phases[0].requests_completed, 6,
        "owed turns of admitted sessions drain instead of being abandoned"
    );
    assert_eq!(trace.cancels, 0);
    assert_eq!(report.ledger().by_status, [6, 0, 0, 0]);
    assert_eq!(
        simulation.phases[0].completion_reason.as_deref(),
        Some("Completed")
    );
}

#[test]
fn duration_and_grace_stops_cancel_live_ids() {
    let mut phase = duration_concurrency_phase("profiling", PhaseRoleSpec::Profiling, 0.5, 4);
    phase.common_mut().grace_period = Some(0.25);
    let work = scheduled("grace", vec![(phase, simple_source(1, 1, 2, 1, None))]);
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(1_000)));
    let simulation = report.simulation().expect("diagnostics");
    assert!(simulation.phases[0].duration_expired);
    assert!(simulation.phases[0].grace_expired);
    assert!(trace.cancels > 0);
    assert!(
        simulation.phases[0].requests_cancelled > 0,
        "grace expiry cancels every live id"
    );
    // Every cancelled id still has an engine terminal.
    let cancelled = report.ledger().by_status[2];
    assert!(cancelled > 0);
    assert_eq!(
        report.ledger().submitted,
        report.ledger().by_status.iter().sum::<u64>()
    );
}

#[test]
fn deadline_tie_resolves_canceled_on_the_follower_clock() {
    let phase = duration_concurrency_phase("profiling", PhaseRoleSpec::Profiling, 0.1, 1);
    let work = scheduled(
        "deadline_tie",
        vec![(phase, simple_source(1, 1, 2, 1, None))],
    );
    let (report, _) = run_scripted_with(work, Script::fixed(ms(100)));
    assert_eq!(report.ledger().submitted, 1);
    assert_eq!(
        report.ledger().by_status,
        [0, 0, 1, 0],
        "a workload deadline at T wins against a completion at T"
    );
    assert!(report.simulation().expect("diagnostics").phases[0].duration_expired);
    assert!(report.render_text().contains("deadline at instant T wins"));
}

#[test]
fn cancellation_deadline_tie_resolves_canceled_before_engine_completion() {
    let mut phase = concurrency_phase("profiling", PhaseRoleSpec::Profiling, 1, 1);
    phase.common_mut().cancellation = Some(CancellationSpec {
        rate: 100.0,
        delay: 0.1,
    });
    // No duration/grace stop: only this request's cancellation timer can win
    // the tie. Its deadline and the scripted completion are both at 100ms.
    let work = scheduled(
        "cancellation_deadline_tie",
        vec![(phase, simple_source(1, 1, 2, 1, None))],
    );
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(100)));
    assert_eq!(trace.submitted_at, [0]);
    assert_eq!(
        trace.terminals,
        [TerminalStatus::Canceled],
        "the host polls the cancellation deadline before settling the completion at 100ms"
    );
    assert_eq!(trace.cancels, 1);
    assert_eq!(report.ledger().submitted, 1);
    assert_eq!(report.ledger().by_status, [0, 0, 1, 0]);
    let raw = report.to_json();
    let record: aiperf_core::model::metrics::RecordIngest =
        serde_json::from_value(raw["records"][0]["metrics"].clone()).unwrap();
    assert!(record.errored && !record.canceled, "{raw}");
    assert_eq!(
        aiperf_core::model::metrics::outcome::Outcome::of_record(&record),
        aiperf_core::model::metrics::outcome::Outcome::Failed,
        "a hosted configured cancellation must not enter a success cohort",
    );
    let phase = &report.simulation().expect("diagnostics").phases[0];
    assert!(!phase.duration_expired);
    assert!(!phase.grace_expired);
    assert_eq!(phase.requests_cancelled, 0);
    assert_eq!(phase.request_errors, 1);
    assert_eq!(record.error_details.as_ref().unwrap().code, Some(499));
    assert_eq!(record.cancellation_observed_ns, Some(ms(100)));
}

#[test]
fn configured_cancellation_delay_follows_each_late_arrival_not_phase_start() {
    let mut phase = rate_phase(
        ArrivalPattern::Constant,
        "profiling",
        PhaseRoleSpec::Profiling,
        20.0,
        2,
    );
    phase.common_mut().cancellation = Some(CancellationSpec {
        rate: 100.0,
        delay: 0.1,
    });
    let work = scheduled(
        "late_arrival_cancellation",
        vec![(phase, simple_source(1, 1, 2, 1, None))],
    );
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(1_000)));
    assert_eq!(trace.submitted_at, [ms(50), ms(100)]);
    assert_eq!(
        trace.canceled_arrivals,
        [(ms(50), ms(150)), (ms(100), ms(200))]
    );
    assert_eq!(report.ledger().by_status, [0, 0, 2, 0]);
    assert_eq!(report.ledger().superseded_cancels, 0);
}

#[test]
fn concurrency_ramp_raises_admission_over_time() {
    let mut phase = duration_concurrency_phase("profiling", PhaseRoleSpec::Profiling, 1.0, 4);
    phase.common_mut().concurrency_ramp = Some(ramp(0.5));
    let work = scheduled(
        "concurrency_ramp",
        vec![(phase, simple_source(1, 1, 2, 1, None))],
    );
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(100)));
    assert_eq!(
        report.ledger().by_status.iter().sum::<u64>(),
        report.ledger().submitted
    );
    assert!(
        trace.max_live_between(0, ms(150)) <= 1,
        "the ramp starts at one concurrent session: {:?}",
        trace.live_at
    );
    assert!(
        trace.max_live_between(ms(500), ms(1_000)) >= 3,
        "the ramp reaches the authored concurrency: {:?}",
        trace.live_at
    );
}

#[test]
fn prefill_ramp_raises_first_token_admission_over_time() {
    let mut phase = duration_concurrency_phase("profiling", PhaseRoleSpec::Profiling, 1.0, 8);
    phase.common_mut().prefill_concurrency = Some(4);
    phase.common_mut().prefill_ramp = Some(ramp(0.5));
    let work = scheduled(
        "prefill_ramp",
        vec![(phase, simple_source(1, 1, 2, 1, None))],
    );
    let mut script = Script::fixed(ms(200));
    script.first_token_divisor = 2;
    let (report, trace) = run_scripted_with(work, script);
    assert_eq!(
        report.ledger().by_status.iter().sum::<u64>(),
        report.ledger().submitted
    );
    assert!(
        trace.max_prefill_between(0, ms(150)) <= 1,
        "the prefill ramp starts at one awaiting-first-token request: {:?}",
        trace.prefill_at
    );
    assert!(
        trace.max_prefill_between(ms(500), ms(1_000)) >= 3,
        "the prefill ramp reaches the authored cap: {:?}",
        trace.prefill_at
    );
}

#[test]
fn rate_ramp_shrinks_inter_arrival_gaps() {
    let mut common = common("profiling", PhaseRoleSpec::Profiling);
    common.duration = Some(0.6);
    common.rate_ramp = Some(ramp(0.6));
    let phase = PhaseSpec::Constant {
        common,
        rate: 100.0,
        concurrency: None,
    };
    let work = scheduled("rate_ramp", vec![(phase, simple_source(1, 1, 2, 1, None))]);
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(2)));
    assert!(report.ledger().submitted >= 8);
    let gaps: Vec<i64> = trace
        .submitted_at
        .windows(2)
        .map(|window| window[1] - window[0])
        .collect();
    let early: i64 = gaps.iter().take(4).sum();
    let late: i64 = gaps.iter().rev().take(4).sum();
    assert!(late < early, "a rate ramp shrinks gaps: early={gaps:?}");
}

#[test]
fn rate_series_tracks_authored_control_points() {
    let mut common = common("profiling", PhaseRoleSpec::Profiling);
    common.duration = Some(0.8);
    common.rate_series = Some(RateSeriesSpec {
        points: vec![
            RateSeriesPointSpec {
                time_s: 0.0,
                qps: 20.0,
            },
            RateSeriesPointSpec {
                time_s: 0.6,
                qps: 100.0,
            },
        ],
    });
    let phase = PhaseSpec::Constant {
        common,
        rate: 100.0,
        concurrency: None,
    };
    let work = scheduled(
        "rate_series",
        vec![(phase, simple_source(1, 1, 2, 1, None))],
    );
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(2)));
    assert!(report.ledger().submitted >= 8);
    let gaps: Vec<i64> = trace
        .submitted_at
        .windows(2)
        .map(|window| window[1] - window[0])
        .collect();
    let early: i64 = gaps.iter().take(3).sum();
    let late: i64 = gaps.iter().rev().take(3).sum();
    assert!(late < early, "rate series gaps shrink: {gaps:?}");
}

#[test]
fn adaptive_scale_reports_final_setting_and_labels_correlation_diagnostic() {
    let work = scheduled(
        "adaptive",
        vec![(
            adaptive_concurrency_phase(10.0),
            simple_source(1, 1, 2, 1, None),
        )],
    );
    let mut script = Script::fixed(ms(10));
    script.latency_per_live_ns = ms(40);
    let report = run_scripted(work, script);
    let simulation = report.simulation().expect("diagnostics");
    let adaptive = simulation.adaptive.as_ref().expect("adaptive outcome");
    assert_eq!(adaptive.control_variable, "concurrency");
    assert_eq!(adaptive.status, "completed");
    let final_value = adaptive
        .final_control_value
        .expect("the report lists the final controller setting");
    assert!(
        (final_value - 3.0).abs() < 0.001,
        "boundary concurrency is three, got {final_value}"
    );
    assert!(
        adaptive.correlation.diagnostic,
        "the wall-clock correlation is diagnostic, not a measurement"
    );
    let json = report.to_json();
    assert_eq!(json["simulation"]["adaptive"]["final_control_value"], 3.0);
    assert_eq!(
        json["simulation"]["adaptive"]["correlation"]["diagnostic"],
        true
    );
    assert_eq!(
        json["simulation"]["adaptive"]["correlation"]["label"],
        "diagnostic"
    );
    assert!(
        report
            .render_text()
            .contains("diagnostic, not a measurement")
    );
}

fn threshold_phase(
    threshold: f64,
    requests: u64,
    concurrency: usize,
    cancellation: Option<CancellationSpec>,
) -> PhaseSpec {
    let mut common = common("profiling", PhaseRoleSpec::Profiling);
    common.requests = Some(requests);
    common.failed_request_threshold = Some(threshold);
    common.cancellation = cancellation;
    PhaseSpec::Concurrency {
        common,
        concurrency,
    }
}

fn fixed_threshold_phase(threshold: f64) -> PhaseSpec {
    let mut common = common("profiling", PhaseRoleSpec::Profiling);
    common.failed_request_threshold = Some(threshold);
    PhaseSpec::FixedSchedule {
        common,
        auto_offset: true,
        start_offset: None,
        end_offset: None,
        concurrency: None,
    }
}

#[test]
fn failed_request_threshold_trips_on_rejected_terminals() {
    let work = scheduled(
        "threshold_rejected",
        vec![(fixed_threshold_phase(0.1), fixed_source_n(100, 1.0, 2, 1))],
    );
    let failed = match drive_scripted(
        work,
        Script::fixed(ms(10)).status(|_| TerminalStatus::Rejected),
    ) {
        (Ok(_), _) => panic!("a breached failed-request threshold must not publish a benchmark"),
        (Err(failed), _) => failed,
    };
    let reason = match &failed.cause {
        crate::hosted::FailureCause::Aborted(crate::hosted::AbortCause::Participant(reason)) => {
            reason.clone()
        }
        other => panic!("threshold breach is an AIPerf participant failure: {other:?}"),
    };
    assert!(
        reason.contains("failed_request_threshold"),
        "the failure names the threshold: {reason}"
    );
    assert!(
        reason.contains("10/10"),
        "rejected terminals are the ones counted: {reason}"
    );
    assert!(
        failed
            .report
            .render_text()
            .contains("failed_request_threshold"),
        "{}",
        failed.report.render_text()
    );
}

#[test]
fn failed_request_threshold_counts_failed_terminals() {
    let work = scheduled(
        "threshold_failed",
        vec![(fixed_threshold_phase(0.1), fixed_source_n(100, 1.0, 2, 1))],
    );
    let failed = match drive_scripted(
        work,
        Script::fixed(ms(10)).status(|_| TerminalStatus::Failed),
    ) {
        (Ok(_), _) => panic!("a breached failed-request threshold must not publish a benchmark"),
        (Err(failed), _) => failed,
    };
    let reason = match &failed.cause {
        crate::hosted::FailureCause::Aborted(crate::hosted::AbortCause::Participant(reason)) => {
            reason.clone()
        }
        other => panic!("threshold breach is an AIPerf participant failure: {other:?}"),
    };
    assert!(
        reason.contains("10/10"),
        "failed terminals count toward the threshold: {reason}"
    );
}

/// One rejection in twenty is 5%, below a 10% limit: the threshold is a ratio,
/// not a trip on the first rejected terminal.
fn one_rejection_then_completed(ordinal: u64) -> TerminalStatus {
    if ordinal == 0 {
        TerminalStatus::Rejected
    } else {
        TerminalStatus::Completed
    }
}

#[test]
fn failed_request_threshold_below_the_ratio_does_not_trip() {
    let work = scheduled(
        "threshold_below",
        vec![(fixed_threshold_phase(0.1), fixed_source_n(20, 1.0, 2, 1))],
    );
    let report = run_scripted(
        work,
        Script::fixed(ms(10)).status(one_rejection_then_completed),
    );
    let simulation = report.simulation().expect("diagnostics");
    assert_eq!(
        simulation.phases[0].requests_sent, 20,
        "a rejection ratio below the limit must not abort: {:?}",
        simulation.phases[0]
    );
    assert_eq!(
        simulation.phases[0].request_errors, 1,
        "the rejected terminal is still counted as an error"
    );
    assert_eq!(
        simulation.phases[0].completion_reason.as_deref(),
        Some("Completed")
    );
    assert_eq!(report.ledger().by_status[1], 1);
    assert_eq!(report.ledger().by_status[0], 19);
}

#[test]
fn failed_request_threshold_counts_configured_cancellation_errors() {
    let work = scheduled(
        "threshold_configured_cancellation",
        vec![(
            threshold_phase(
                0.1,
                100,
                4,
                Some(CancellationSpec {
                    rate: 100.0,
                    delay: 0.001,
                }),
            ),
            simple_source(1, 1, 2, 1, None),
        )],
    );
    let (failed, trace) = match drive_scripted(work, Script::fixed(ms(10))) {
        (Ok(_), _) => panic!("configured 499 errors must trip the failed-request threshold"),
        (Err(failed), trace) => (failed, trace),
    };
    let reason = match &failed.cause {
        crate::hosted::FailureCause::Aborted(crate::hosted::AbortCause::Participant(reason)) => {
            reason
        }
        other => panic!("threshold breach is an AIPerf participant failure: {other:?}"),
    };
    assert!(reason.contains("failed_request_threshold"), "{reason}");
    assert!(trace.submitted_at.len() < 100);
    assert!(trace.terminals.contains(&TerminalStatus::Canceled));
    assert!(
        !trace.terminals.contains(&TerminalStatus::Failed),
        "the engine ledger stays physically Canceled, not Failed"
    );
}

#[test]
fn failed_request_threshold_ignores_workload_cancellation() {
    let mut phase = duration_concurrency_phase("profiling", PhaseRoleSpec::Profiling, 0.01, 12);
    phase.common_mut().failed_request_threshold = Some(0.1);
    let work = scheduled(
        "threshold_workload_cancellation",
        vec![(phase, simple_source(1, 1, 2, 1, None))],
    );
    let report = run_scripted(work, Script::fixed(ms(100)));
    let phase = &report.simulation().expect("diagnostics").phases[0];
    assert!(phase.duration_expired);
    assert_eq!(phase.requests_cancelled, 12);
    assert_eq!(phase.request_errors, 0);
    assert_eq!(report.ledger().by_status, [0, 0, 12, 0]);
}

#[path = "scheduled_ordering_tests.rs"]
mod scheduled_ordering;

/// Explicit disabled-delay host: close start and send feedback rounds before
/// transferring engine custody. This acts on submissions, never infers lifecycle
/// facts from later tokens or terminals, and retains all newly returned actions.
pub(super) fn zero_delay_host(mut output: StepOutput, work: &mut HostedWorkload) -> StepOutput {
    let Some(at) = output.submits.first().map(|request| request.ready_at) else {
        return output;
    };
    let mut queued = std::mem::take(&mut output.submits);
    let mut awaiting_engine: Vec<crate::hosted::SubmitRequest> = Vec::new();
    while !queued.is_empty() {
        let mut active = std::mem::take(&mut queued);
        for stage in 0..2 {
            if active.is_empty() {
                break;
            }
            let observations: Vec<_> = active
                .iter()
                .map(|request| {
                    assert_eq!(request.ready_at, at, "handoff must be stamped at emission");
                    if stage == 0 {
                        Observation::TransportStarted { id: request.id, at }
                    } else {
                        Observation::RequestSent { id: request.id, at }
                    }
                })
                .collect();
            let mut reaction = work
                .step(StepInput {
                    now: at,
                    observations: &observations,
                    halt: None,
                })
                .expect("explicit zero-delay lifecycle round");
            loop {
                queued.append(&mut reaction.submits);
                let mut acknowledgements = Vec::new();
                for id in reaction.cancels {
                    if let Some(index) = queued.iter().position(|request| request.id == id) {
                        queued.remove(index);
                        acknowledgements.push(Observation::WithdrawnBeforeDispatch { id, at });
                    } else {
                        let started = if let Some(index) =
                            active.iter().position(|request| request.id == id)
                        {
                            active.remove(index);
                            true
                        } else if let Some(index) =
                            awaiting_engine.iter().position(|request| request.id == id)
                        {
                            awaiting_engine.remove(index);
                            true
                        } else {
                            false
                        };
                        if started {
                            acknowledgements.push(Observation::TerminalBeforeEngine {
                                id,
                                at,
                                outcome: ClientOutcome::Canceled,
                            });
                        } else {
                            output.cancels.push(id);
                        }
                    }
                }
                output.scrape |= reaction.scrape;
                output.next_wakeup = reaction.next_wakeup;
                if acknowledgements.is_empty() {
                    break;
                }
                reaction = work
                    .step(StepInput {
                        now: at,
                        observations: &acknowledgements,
                        halt: None,
                    })
                    .expect("explicit zero-delay cancellation acknowledgement");
            }
        }
        awaiting_engine.append(&mut active);
    }
    // Close every newly enabled start/send reaction before claiming engine
    // custody. The engine script receives only these surviving submissions.
    if !awaiting_engine.is_empty() {
        let observations: Vec<_> = awaiting_engine
            .iter()
            .map(|request| Observation::EngineArrived { id: request.id, at })
            .collect();
        let mut reaction = work
            .step(StepInput {
                now: at,
                observations: &observations,
                halt: None,
            })
            .expect("explicit zero-delay engine arrival round");
        assert!(
            reaction.submits.is_empty(),
            "engine arrival has no workload callback"
        );
        assert!(
            reaction
                .cancels
                .iter()
                .all(|id| !awaiting_engine.iter().any(|request| request.id == *id)),
            "engine arrival has no workload callback"
        );
        output.cancels.append(&mut reaction.cancels);
        output.scrape |= reaction.scrape;
        output.next_wakeup = reaction.next_wakeup;
    }
    output.submits = awaiting_engine;
    output
}
