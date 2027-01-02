// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared native lowering, with token-only prepared request payloads.

use crate::hosted::plan::{HostedDataset, HostedLoweringInputs, HostedLoweringMode, HostedPlan};
use crate::hosted::{
    EmbedError, HostEnvironment, PreparationSummary, PromptIdentity, PromptProvenance,
    PromptSource, RequestHints,
    prompts::{PreparedPrompt, TraceIdentities},
};
use crate::input::online_tokenizer::{OnlineTokenizerSourceResolver, ResolvedTokenizerSource};
use crate::lowering::{self, LoweringContext, WorkloadConfigV2};
use aiperf_core::config::model::BenchmarkRun;
use std::{collections::BTreeMap, num::NonZeroU32, sync::Arc};

#[derive(Clone)]
pub struct PreparedTurn {
    pub prompt: PreparedPrompt,
    pub hints: RequestHints,
    /// Whether this prompt came through endpoint rendering rather than exact
    /// authored token IDs or a trace-hash program.
    pub prefer_materialized_body: bool,
    /// Where this turn's session cache-bust marker lands, when it has one.
    marker: Option<Arc<MarkerCarrier>>,
}

/// Where a trajectory turn's per-session cache-bust marker lands in its
/// rendered prompt. Live projection inserts the marker into the request body;
/// a token-only prompt carries it only by rendering the marked window again,
/// once the session's marker exists.
struct MarkerCarrier {
    /// One conversation-wide history shared by every marked turn, re-resolved
    /// at emission so delta-context tools and raw_system inherit exactly as live.
    conversation: Arc<crate::dataset::model::Conversation>,
    /// This carrier's zero-based position in the shared conversation.
    turn_index: usize,
    /// Effective dataset/conversation context mode for inheritance.
    context_mode: crate::dataset::model::ConversationContextMode,
    /// The recorded window's intrinsic message patch: its carrier message's
    /// position in the resolved window, with the patch's layout. The
    /// trajectory route compiles Chat programs only, and the Chat body drops
    /// `raw_system`, so a patched message is the only carrier that reaches
    /// the rendered prompt.
    position: usize,
    patch: crate::dataset::program_bindings::MessageTextPatch,
    before: String,
    after: String,
}

/// The run-wide state a marked prompt is rendered again from.
struct MarkerRenderer {
    segments: Arc<dyn aiperf_core::segment_store::segment::SegmentStore>,
    programs: Arc<aiperf_core::segment_store::program::ProgramArena>,
    renderer: Arc<crate::hosted::render::HostedRenderer>,
}

/// Whether a message patch applies in `phase`: a warmup-only patch marks
/// warmup requests alone, as live projection selects its prepared roots.
fn patch_applies(
    scope: crate::dataset::program_bindings::MessagePatchScope,
    phase: aiperf_core::model::exchange::credit::CreditPhase,
) -> bool {
    scope != crate::dataset::program_bindings::MessagePatchScope::WarmupOnly
        || phase == aiperf_core::model::exchange::credit::CreditPhase::Warmup
}

/// A participant's recent marked renders, so re-emitting the same marked turn
/// (a retry, or a second phase over the same session marker) does not render
/// and tokenize its whole history again. Bounded: a long run keeps only the
/// most recent renders, which are the ones a retry can reach.
#[derive(Default)]
pub struct MarkedPromptCache {
    entries: std::collections::HashMap<MarkedPromptKey, Arc<[u32]>>,
    order: std::collections::VecDeque<MarkedPromptKey>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct MarkedPromptKey {
    conversation: String,
    turn: usize,
    warmup: bool,
    marker: Arc<str>,
}

impl MarkedPromptCache {
    const CAPACITY: usize = 256;

    fn get(&self, key: &MarkedPromptKey) -> Option<Arc<[u32]>> {
        self.entries.get(key).cloned()
    }

    fn insert(&mut self, key: MarkedPromptKey, ids: Arc<[u32]>) {
        if self.entries.insert(key.clone(), ids).is_none() {
            self.order.push_back(key);
            if self.order.len() > Self::CAPACITY
                && let Some(oldest) = self.order.pop_front()
            {
                self.entries.remove(&oldest);
            }
        }
    }
}

#[derive(Default)]
pub struct PreparedPrompts {
    pub turns: BTreeMap<String, BTreeMap<usize, PreparedTurn>>,
    pub inventory: crate::hosted::HintInventory,
    pub graph: Option<crate::hosted::graph_hosted::runtime::PreparedGraph>,
    pub renderer: Option<Arc<crate::hosted::render::HostedRenderer>>,
    pub tokenizer_name: Option<String>,
    pub tokenizer_revision: Option<String>,
    markers: Option<MarkerRenderer>,
}
impl PreparedPrompts {
    /// The prompt a turn submits: the exact materialized body for a rendered
    /// turn when available, otherwise its prepared ids. Exact authored token
    /// IDs and trace programs never re-render. When the session carries a
    /// cache-bust marker (`marker`, the full text the live request inserts) and
    /// no materialized body exists, the same window is rendered again with the
    /// marker where live projection places it.
    pub fn emitted_prompt(
        &self,
        (conversation, index): (&str, usize),
        materialized_body: Option<&[u8]>,
        marker: Option<&str>,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
        cache: &mut MarkedPromptCache,
    ) -> anyhow::Result<crate::hosted::PromptProgram> {
        let payload = self.get(conversation, index)?;
        let prompt = payload.prompt.expand();
        // A length-only turn has no authored text to replace. Endpoint literals,
        // request metadata, and prompt-reaching extras are not that text either,
        // so preserve its generated geometry instead of relabelling it Authored.
        if payload.prefer_materialized_body
            && prompt.provenance.identity == PromptIdentity::LengthOnly
        {
            return Ok(prompt);
        }
        if payload.prefer_materialized_body
            && let Some(body) = materialized_body
        {
            let renderer = self.renderer.as_ref().ok_or_else(|| {
                anyhow::anyhow!("materialized scheduled prompt has no retained renderer")
            })?;
            match renderer.render_materialized(body)? {
                Some(ids)
                    if ids.is_empty()
                        && prompt.provenance.identity == PromptIdentity::LengthOnly =>
                {
                    return Ok(prompt);
                }
                Some(ids) => {
                    let provenance = if prompt.provenance.identity == PromptIdentity::LengthOnly {
                        PromptProvenance {
                            identity: PromptIdentity::Authored,
                            authored_prefix_tokens: u32::try_from(ids.len()).map_err(|_| {
                                anyhow::anyhow!(
                                    "materialized prompt exceeds the u32 prompt-length bound"
                                )
                            })?,
                            source: PromptSource::Tokenizer {
                                name: self.tokenizer_name.clone().ok_or_else(|| {
                                    anyhow::anyhow!(
                                        "materialized scheduled prompt has no tokenizer identity"
                                    )
                                })?,
                                revision: self.tokenizer_revision.clone(),
                            },
                        }
                    } else {
                        prompt.provenance
                    };
                    return Ok(crate::hosted::PromptProgram {
                        ids: ids.into(),
                        provenance,
                    });
                }
                None if prompt.provenance.identity == PromptIdentity::LengthOnly => {
                    return Ok(prompt);
                }
                None => {
                    anyhow::bail!("materialized scheduled prompt has no tokenizable input");
                }
            }
        }
        let (Some(carrier), Some(marker)) = (payload.marker.as_deref(), marker) else {
            return Ok(prompt);
        };
        if !patch_applies(carrier.patch.scope, phase) {
            return Ok(prompt);
        }
        let key = MarkedPromptKey {
            conversation: conversation.to_owned(),
            turn: index,
            warmup: phase == aiperf_core::model::exchange::credit::CreditPhase::Warmup,
            marker: Arc::from(marker),
        };
        if let Some(ids) = cache.get(&key) {
            return Ok(crate::hosted::PromptProgram {
                ids,
                provenance: prompt.provenance,
            });
        }
        let marker_renderer = self
            .markers
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("marked prompt has no retained renderer"))?;
        let mut turn = crate::dataset::request::resolve_full_turn_for_preparation(
            marker_renderer.segments.as_ref(),
            &marker_renderer.programs,
            carrier.conversation.as_ref(),
            carrier.turn_index,
            carrier.context_mode,
        )?;
        // The patch binds the marker's digest as its session value between
        // its literal edges, exactly as live projection fills it.
        let text = match carrier.patch.value {
            Some(value) => {
                let digest = aiperf_core::model::exchange::cache_bust::rid_digest(marker)
                    .filter(|digest| digest.len() == usize::from(value.width))
                    .ok_or_else(|| {
                        anyhow::anyhow!("session cache-bust marker does not fit its message patch")
                    })?;
                format!("{}{digest}{}", carrier.before, carrier.after)
            }
            None => format!("{}{}", carrier.before, carrier.after),
        };
        let message = turn
            .raw_messages
            .as_mut()
            .and_then(|messages| messages.get_mut(carrier.position))
            .ok_or_else(|| anyhow::anyhow!("message patch carrier is absent"))?;
        crate::dataset::request::cache_bust::mark_message(message, &text, carrier.patch.edge);
        let ids: Arc<[u32]> = marker_renderer
            .renderer
            .render(
                &turn,
                crate::hosted::render::RequestContext::scheduled(conversation),
                phase,
            )?
            .ok_or_else(|| anyhow::anyhow!("marked prompt has no tokenizable input"))?
            .into();
        cache.insert(key, ids.clone());
        Ok(crate::hosted::PromptProgram {
            ids,
            provenance: prompt.provenance,
        })
    }

    pub fn get(&self, conversation: &str, turn: usize) -> anyhow::Result<&PreparedTurn> {
        self.turns
            .get(conversation)
            .and_then(|turns| turns.get(&turn))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "submission has no prepared prompt: conversation {conversation:?}, turn {turn}"
                )
            })
    }
}

/// Charge authored length-only amplification across the entire prepared corpus,
/// before allocating. Token-native inputs and trace programs retain their own bounds.
pub struct LengthOnlyExpansion {
    pub remaining: usize,
}
impl Default for LengthOnlyExpansion {
    fn default() -> Self {
        Self {
            remaining: crate::dataset::loaders::agentic::DEFAULT_MAX_EXPANDED_TOKENS,
        }
    }
}
impl LengthOnlyExpansion {
    fn allocate(&mut self, tokens: u64) -> Result<Vec<u32>, EmbedError> {
        let refusal = || EmbedError::Unsupported {
            what: "length-only prompt expansion".into(),
            why: format!(
                "authored input_tokens exceeds the remaining preparation expansion budget of {} tokens",
                self.remaining
            ),
        };
        let count = usize::try_from(tokens).map_err(|_| refusal())?;
        let remaining = self.remaining.checked_sub(count).ok_or_else(refusal)?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(count).map_err(|_| EmbedError::Unsupported {
            what: "length-only prompt allocation".into(),
            why: format!("cannot reserve storage for {count} authored input_tokens within the preparation expansion budget"),
        })?;
        ids.resize(count, 0);
        self.remaining = remaining;
        Ok(ids)
    }
}

pub struct TokenizerSources<'a>(&'a HostEnvironment);
impl OnlineTokenizerSourceResolver for TokenizerSources<'_> {
    /// An offline snapshot loads under its own path, as the oracle loads one;
    /// an online resolution keeps the native resolver's repository identity.
    fn resolve_with_identity(
        &self,
        name: &str,
        revision: &str,
        trust_remote_code: bool,
    ) -> anyhow::Result<ResolvedTokenizerSource> {
        if name
            .parse::<aiperf_core::tokenizers::TiktokenEncoding>()
            .is_ok()
            || aiperf_core::tokenizers::is_local_tokenizer_path(name)
        {
            return Ok(ResolvedTokenizerSource::by_path(name.into()));
        }
        if self.0.offline {
            let path = match &self.0.cache_dir {
                Some(cache) => {
                    aiperf_core::tokenizers::offline_snapshot_in_cache(cache, name, revision)?
                }
                None => aiperf_core::tokenizers::offline_snapshot_directory(name, revision)?,
            };
            return path
                .to_str()
                .map(|source| ResolvedTokenizerSource::by_path(source.to_owned()))
                .ok_or_else(|| anyhow::anyhow!("tokenizer cache path is not UTF-8"));
        }
        // Hosted acquisition never attaches the ambient `.netrc` credential.
        crate::input::online_tokenizer::NativeOnlineTokenizerSourceResolver::without_ambient_netrc()
            .resolve_with_identity(name, revision, trust_remote_code)
    }
}

pub mod generated_identity;

/// An offline preparation refused an acquisition that no cache-only route
/// covers. Preparation reports it as a dataset acquisition failure.
#[derive(Debug)]
pub struct OfflineAcquisitionRefusal(pub String);

impl std::fmt::Display for OfflineAcquisitionRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for OfflineAcquisitionRefusal {}

pub struct PreparedCorpus {
    pub plan: HostedPlan,
    /// The core endpoint registry the run resolved its profiles from; hosted
    /// rendering prepares the default profile's endpoint from the same registry.
    registry: aiperf_core::endpoints::EndpointRegistry,
}

pub fn lower(run: &BenchmarkRun, env: &HostEnvironment) -> anyhow::Result<PreparedCorpus> {
    use aiperf_core::protocol::sidecar_input::SidecarInputAdapterResolver;
    let mut deterministic = run.clone();
    let profile_seed = generated_identity::supply_nonce(&mut deterministic.cfg.datasets)?;
    if profile_seed.is_none() {
        deterministic.random_seed.get_or_insert(0);
    }
    let run = &deterministic;
    let sidecars = crate::input::execution_input::sidecars_for_run(run)?;
    let sidecars =
        aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new()
            .prepare(&sidecars.authored_inputs())?;
    let endpoints = aiperf_core::endpoints::EndpointRegistry::builtin()?;
    let registry = endpoints.clone();
    let profiles =
        aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2(run, &endpoints)?;
    crate::dataset::link();
    let dataset_formats = crate::dataset::loaders::LoaderRegistry::with_builtin_formats()?;
    let inputs = HostedLoweringInputs {
        endpoints,
        dataset_formats,
        graph_inputs: Arc::new(
            crate::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::with_acquisition(
                crate::hosted::preparation::acquisition_policy(env),
            ),
        ),
        // `offline` is enforced by the load itself, not only by the precheck.
        dataset_inputs: Arc::new(
            crate::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::with_acquisition(
                crate::hosted::preparation::acquisition_policy(env),
            ),
        ),
        sidecar_inputs: Arc::new(sidecars),
        profiles,
        // Hosted lowering never performs media I/O: a path or remote reference
        // is refused before the loader can read it.
        media_resolver: Some(Arc::new(crate::hosted::media::HostedMediaResolver)),
    };
    let (kind, raw) = crate::input::execution_input::factory_workload_input_resolved(run)?;
    // Public Hub graph sources remain outside the production remote-file
    // resolver. Remote file graphs use the policy-carrying graph resolver above.
    if env.offline
        && kind.as_str() == "graph"
        && let Some(source) = crate::hosted::preparation::offline_graph_acquisition(&run.cfg)
    {
        return Err(OfflineAcquisitionRefusal(format!(
            "offline mode: {source} on a graph workload is acquired outside the cache-only \
             dataset route and would reach the network; pass a local file or prepare online"
        ))
        .into());
    }
    let sources = TokenizerSources(env);
    let mode = if kind.as_str() == "graph" && run.cfg.replay_engine.as_deref() == Some("trajectory")
    {
        HostedLoweringMode::Trajectory
    } else if kind.as_str() == "graph" {
        HostedLoweringMode::Graph
    } else {
        anyhow::ensure!(
            kind.as_str() == "scheduled",
            "graph hosting is a separate seam unit"
        );
        HostedLoweringMode::Scheduled
    };
    let context = LoweringContext::new(
        inputs.endpoints,
        inputs.dataset_formats,
        inputs.graph_inputs,
        inputs.dataset_inputs,
        inputs.sidecar_inputs,
        inputs.profiles,
        inputs.media_resolver,
    )?;
    let config: WorkloadConfigV2 = serde_json::from_str(raw.get())?;
    let mut plan = match mode {
        HostedLoweringMode::Trajectory => {
            let (mut plan, tokenizer) =
                lowering::lower_hosted_trajectory(run, &context, &config, &sources)?;
            plan.prepared_tokenizer = Some(tokenizer);
            crate::hosted::plan::hosted_plan_from_canonical(plan, None)
        }
        HostedLoweringMode::Graph => crate::hosted::plan::hosted_plan_from_canonical(
            lowering::graph::lower_hosted_graph(run, &context, &config, &sources)?,
            None,
        ),
        HostedLoweringMode::Scheduled => {
            let prepared = lowering::lower_hosted_scheduled(run, &context, &config, &sources)?;
            crate::hosted::plan::hosted_plan_from_canonical(
                prepared.plan,
                Some(Box::new(prepared.scheduling_hints)),
            )
        }
    };
    if mode == HostedLoweringMode::Graph
        && let Some(seed) = profile_seed
    {
        // The generated source's profile owns the seed. The adapter must see
        // no invented run seed, while execution and identity use its plan seed.
        plan.random_seed = Some(seed);
    }
    Ok(PreparedCorpus { plan, registry })
}

pub fn tokenize(
    corpus: &PreparedCorpus,
    run: &BenchmarkRun,
    summary: &mut PreparationSummary,
) -> Result<Arc<PreparedPrompts>, EmbedError> {
    let plan = &corpus.plan;
    if let HostedDataset::Graph(input) = &plan.dataset {
        summary.loop_replay = input
            .loop_plan
            .as_ref()
            .map(|loop_plan| loop_summary(loop_plan.layout()));
        let tokenizer = plan
            .prepared_tokenizer
            .clone()
            .ok_or_else(|| lowering("graph tokenizer was not retained"))?;
        let renderer_factory =
            hosted_renderer_factory(corpus, tokenizer, plan.tokenizer.apply_chat_template)?;
        let graph = crate::hosted::graph_hosted::runtime::prepare(plan, summary, renderer_factory)?;
        return Ok(Arc::new(PreparedPrompts {
            graph: Some(graph),
            ..Default::default()
        }));
    }
    let HostedDataset::Linear(input) = &plan.dataset else {
        return Err(EmbedError::Unsupported {
            what: "workload graph".into(),
            why: "token preparation requires a canonical linear dataset".into(),
        });
    };
    summary.loop_replay = input.agentic_lanes.loop_layout.as_ref().map(loop_summary);
    if corpus
        .plan
        .scheduling_hints
        .as_ref()
        .is_some_and(|hints| !hints.check_snapshot(&input.dataset))
    {
        return Err(EmbedError::Unsupported {
            what: "hosted scheduling hint dataset snapshot mismatch".into(),
            why: "positional hint coordinates belong to a different immutable prepared dataset"
                .into(),
        });
    }
    let agentic = plan.phases.iter().any(|phase| {
        matches!(
            phase,
            aiperf_core::protocol::protocol_dto::PhaseSpec::AgenticReplay { .. }
        )
    });
    if !agentic
        && input.cache_bust_target.is_some_and(|target| {
            target != aiperf_core::model::exchange::cache_bust::CacheBustTarget::None
        })
    {
        return Err(EmbedError::Unsupported {
            what: "ordinary scheduled cache_bust".into(),
            why: "ordinary scheduled cache-bust markers are not installed by the source factory; AgentX driver markers are separate".into(),
        });
    }
    let tokenizer = plan
        .prepared_tokenizer
        .as_ref()
        .ok_or_else(|| lowering("canonical plan did not retain its resolved tokenizer"))?;
    let name = crate::input::execution_input::resolved_tokenizer_name(run).map_err(native)?;
    let authored_dataset = run
        .cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first());
    let format = input
        .detected_input_format
        .clone()
        .or_else(|| {
            authored_dataset
                .and_then(aiperf_core::config::model::workload_kind::dataset_format_token)
                .map(str::to_owned)
        })
        .unwrap_or_else(|| {
            if matches!(
                authored_dataset,
                Some(aiperf_core::config::model::dataset::Dataset::Synthetic(_))
            ) {
                "synthetic".into()
            } else {
                "unresolved-format".into()
            }
        });
    let apply_template = run
        .cfg
        .tokenizer
        .as_ref()
        .is_some_and(|tokenizer| tokenizer.apply_chat_template);
    let renderer = Arc::new(hosted_renderer(corpus, tokenizer.clone(), apply_template)?);
    // AgentX markers are minted per session tree at run time; preparation
    // records only where each turn's marker lands.
    let marker_target = agentic
        .then_some(input.agentic_cache_bust_target)
        .flatten()
        .filter(|target| {
            *target != aiperf_core::model::exchange::cache_bust::CacheBustTarget::None
        });
    let mut prepared = PreparedPrompts::default();
    let mut identities = TraceIdentities::default();
    let mut length_only = LengthOnlyExpansion::default();
    let mut prepared_turns = 0;
    summary.sessions = input.dataset.conversations().len() as u64;
    summary.prompt_tokens = 0;
    summary.requested_output_tokens = 0;
    for conversation in input.dataset.conversations() {
        for (field, present) in [
            ("conversation.system", conversation.system.is_some()),
            (
                "conversation.user_context",
                conversation.user_context.is_some(),
            ),
        ] {
            if present {
                return Err(EmbedError::Unsupported {
                    what: format!("dataset {format} {field}"),
                    why: "conversation-prefix projection is not installed; the full prompt cannot be labelled Authored".into(),
                });
            }
        }
        let marker = marker_target.map(|target| (target, Arc::new(conversation.clone())));
        for (index, turn) in conversation.turns.iter().enumerate() {
            let mut resolved = crate::dataset::request::resolve_full_turn_for_preparation(
                input.dataset.segments().as_ref(),
                input.dataset.programs(),
                conversation,
                index,
                input.dataset.context_mode(conversation),
            )
            .map_err(|error| {
                if turn.message_program.is_some() {
                    EmbedError::Unsupported {
                        what: format!("dataset {format} recorded window"),
                        why: format!("cannot resolve a complete authored source window: {error}"),
                    }
                } else {
                    native(error)
                }
            })?;
            // Field presence alone never admits a source program: resolution
            // above must prove its window and supply the complete message array.
            let has_resolved_recorded_window =
                turn.message_program.is_some() && resolved.raw_messages.is_some();
            use crate::dataset::model::ConversationContextMode;
            if conversation.turns.len() > 1
                && !matches!(
                    input.dataset.context_mode(conversation),
                    ConversationContextMode::MessageArrayWithResponses
                )
                && turn.trace_hash_ids.is_none()
                && !has_resolved_recorded_window
            {
                return Err(EmbedError::Unsupported {
                    what: format!("dataset {format} prior context"),
                    why: "a full prompt requires a resolved recorded source window; live replies and ordinary delta-history projection are unsupported".into(),
                });
            }
            if !resolved.images.is_empty()
                || resolved
                    .raw_messages
                    .as_ref()
                    .is_some_and(|messages| messages.iter().any(has_media))
                || resolved.lowered.as_ref().is_some_and(|wires| {
                    wires.iter().any(|wire| {
                        serde_json::from_slice::<serde_json::Value>(wire)
                            .is_ok_and(|value| has_media(&value))
                    })
                })
            {
                // No current dataset processor supplies encoder geometry. In
                // particular, pixel dimensions cannot establish model patches.
                return Err(crate::hosted::media::missing_image_geometry());
            }
            if !resolved.audios.is_empty() || !resolved.videos.is_empty() {
                return Err(EmbedError::Unsupported {
                    what: "media geometry".into(),
                    why: "audio/video has no supported processor geometry".into(),
                });
            }
            let mut hints = crate::hosted::hints::from_body(resolved.extra_body.as_ref())?;
            if let Some(table) = &corpus.plan.scheduling_hints {
                let authored = table
                    .get(&input.dataset, conversation.session_id.as_str(), index)
                    .map_err(|_| EmbedError::Unsupported {
                        what: "hosted scheduling hint dataset snapshot mismatch".into(),
                        why: "hint lookup requires its owning prepared dataset".into(),
                    })?;
                if let Some((top, origin)) = authored {
                    let present = |field: &str| {
                        resolved
                            .extra_body
                            .as_ref()
                            .and_then(|body| body.get(field))
                            .is_some_and(|value| !value.is_null())
                    };
                    let conflict = |field: &str| EmbedError::Unsupported {
                        what: format!("{origin}: hosted scheduling hint {field}"),
                        why: format!("top-level {field} conflicts with extra.{field}"),
                    };
                    if let Some(value) = top.priority {
                        if present("priority") && hints.priority != value {
                            return Err(conflict("priority"));
                        }
                        hints.priority = value;
                    }
                    if let Some(value) = top.strict_priority {
                        if present("strict_priority") && hints.strict_priority != value {
                            return Err(conflict("strict_priority"));
                        }
                        hints.strict_priority = value;
                    }
                    if let Some(value) = &top.policy_class {
                        if value.is_empty() {
                            return Err(EmbedError::Unsupported {
                                what: format!("{origin}: hosted scheduling hint policy_class"),
                                why: "policy_class must be a nonempty string".into(),
                            });
                        }
                        if present("policy_class")
                            && hints.policy_class.as_deref() != Some(value.as_str())
                        {
                            return Err(conflict("policy_class"));
                        }
                        hints.policy_class = Some(Arc::from(value.as_str()));
                    }
                }
            }
            prepared.inventory.record(prepared_turns, &hints);
            prepared_turns += 1;
            let mut rendered = false;
            let mut prefer_materialized_body = false;
            let prompt = if let Some(program) = turn.trace_hash_ids {
                let (hashes, width) = input
                    .dataset
                    .programs()
                    .resolve_trace_hash_ids(program, input.dataset.segments().as_ref())
                    .map_err(native)?;
                let width = NonZeroU32::new(u32::try_from(width).map_err(native)?)
                    .ok_or_else(|| lowering("trace corpus block width is zero"))?;
                PreparedPrompt::Trace {
                    namespace: Arc::from(format.as_str()),
                    hashes: hashes.into(),
                    block_tokens: width,
                    input_tokens: u32::try_from(
                        turn.input_tokens.ok_or_else(|| {
                            lowering("trace hash ids have no authored input length")
                        })?,
                    )
                    .map_err(native)?,
                    format: format.clone(),
                }
            } else if let Some(ids) = resolved.raw_token_ids.take() {
                let provenance = PromptProvenance::fully_authored(
                    ids.len(),
                    PromptSource::Tokenizer {
                        name: name.clone(),
                        revision: run.cfg.tokenizer.as_ref().map(|t| t.revision.clone()),
                    },
                )?;
                PreparedPrompt::Tokens {
                    ids: ids.into(),
                    provenance,
                }
            } else {
                prefer_materialized_body = true;
                // Preparation summarizes a profiling body under the authored
                // conversation identity. Emission prefers the exact materialized
                // body because its phase and runtime identity can select different
                // content. A turn with no authored content source has nothing for
                // the endpoint to format; its authored length stands alone.
                let has_content = resolved.raw_payload.is_some()
                    || resolved.lowered.is_some()
                    || resolved.raw_messages.is_some()
                    || !resolved.texts.is_empty();
                let encoded = if !has_content {
                    None
                } else {
                    renderer
                        .render(
                            &resolved,
                            crate::hosted::render::RequestContext::scheduled(
                                conversation.session_id.as_str(),
                            ),
                            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                        )
                        .map_err(|error| {
                            if let Some(refusal) = crate::hosted::render::refusal(&error) {
                                refusal
                            } else if has_resolved_recorded_window {
                                EmbedError::Unsupported {
                                    what: format!("dataset {format} recorded window rendering"),
                                    why: format!(
                                        "the endpoint cannot format the resolved window: {error}"
                                    ),
                                }
                            } else {
                                native(error)
                            }
                        })?
                };
                rendered = encoded.is_some();
                let source = if format == "synthetic" {
                    PromptSource::Synthetic {
                        seed: plan.random_seed.unwrap_or(0),
                    }
                } else {
                    PromptSource::Tokenizer {
                        name: name.clone(),
                        revision: run.cfg.tokenizer.as_ref().map(|t| t.revision.clone()),
                    }
                };
                let (ids, provenance) = match encoded {
                    Some(ids) => {
                        let provenance = PromptProvenance::fully_authored(ids.len(), source)?;
                        (ids, provenance)
                    }
                    None if has_resolved_recorded_window => {
                        return Err(EmbedError::Unsupported {
                                what: format!("dataset {format} recorded window rendering"),
                                why: "the complete source window resolved, but its messages require a compatible prompt renderer; length-only substitution is not supported".into(),
                            });
                    }
                    None => (
                        length_only.allocate(turn.input_tokens.ok_or_else(|| {
                            lowering(
                                "prompt has neither tokenizable content nor an authored length",
                            )
                        })?)?,
                        PromptProvenance::length_only(PromptSource::Synthesized {
                            scheme: "embed-recorded-length-only".into(),
                        }),
                    ),
                };
                PreparedPrompt::Tokens {
                    ids: ids.into(),
                    provenance,
                }
            };
            let marker = match &marker {
                Some((target, marker_conversation))
                    if matches!(prompt, PreparedPrompt::Tokens { .. }) && rendered =>
                {
                    marker_carrier(
                        &input.dataset,
                        marker_conversation.clone(),
                        index,
                        resolved.raw_system.is_some(),
                        *target,
                    )?
                }
                Some(_) if turn.message_patch.is_some() => {
                    return Err(EmbedError::Unsupported {
                        what: format!("dataset {format} cache-bust marker"),
                        why: "the recorded window's marker carrier has no rendered prompt to splice into".into(),
                    });
                }
                _ => None,
            };
            identities.register(&prompt)?;
            let (tokens, identity) = match &prompt {
                PreparedPrompt::Tokens { ids, provenance } => {
                    (ids.len() as u64, provenance.identity)
                }
                PreparedPrompt::Trace { input_tokens, .. } => {
                    (*input_tokens as u64, PromptIdentity::Authored)
                }
            };
            summary.prompt_tokens += tokens;
            summary.requested_output_tokens += u64::from(
                turn.max_tokens
                    .unwrap_or(input.default_output_tokens as u32),
            );
            match identity {
                PromptIdentity::Authored => summary.prompt_identity.authored_tokens += tokens,
                PromptIdentity::LengthOnly => summary.prompt_identity.length_only_tokens += tokens,
            }
            prepared
                .turns
                .entry(conversation.session_id.as_str().into())
                .or_default()
                .insert(
                    index,
                    PreparedTurn {
                        prompt,
                        hints,
                        prefer_materialized_body,
                        marker,
                    },
                );
        }
    }
    identities.validate()?;
    if marker_target.is_some() {
        prepared.markers = Some(MarkerRenderer {
            segments: input.dataset.segments().clone(),
            programs: input.dataset.programs().clone(),
            renderer: renderer.clone(),
        });
    }
    prepared.renderer = Some(renderer);
    prepared.tokenizer_name = Some(name);
    prepared.tokenizer_revision = run
        .cfg
        .tokenizer
        .as_ref()
        .map(|tokenizer| tokenizer.revision.clone());
    summary.hints = prepared.inventory.clone();
    Ok(Arc::new(prepared))
}

/// The run's default endpoint profile prepared exactly as a live worker
/// prepares it, for differential tests that drive the live request path.
#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::expect_used,
    reason = "test-util fixture: a prepared corpus always carries a preparable default endpoint profile"
)]
pub fn default_endpoint(
    corpus: &PreparedCorpus,
) -> Box<dyn aiperf_core::endpoints::PreparedEndpoint> {
    let crate::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) =
        &corpus.plan.endpoint;
    let profile = profiles
        .iter()
        .find(|profile| profile.profile_id == "default")
        .expect("the default endpoint profile");
    corpus
        .registry
        .prepare(&profile.endpoint_id, profile.config.clone())
        .expect("the default endpoint prepares")
}

/// Cloneable construction inputs for the run's default endpoint profile.
pub fn hosted_renderer_factory(
    corpus: &PreparedCorpus,
    tokenizer: Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    apply_chat_template: bool,
) -> Result<crate::hosted::render::HostedRendererFactory, EmbedError> {
    let crate::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) =
        &corpus.plan.endpoint;
    let profile = profiles
        .iter()
        .find(|profile| profile.profile_id == "default")
        .cloned()
        .ok_or_else(|| lowering("the default endpoint profile is absent"))?;
    let model = corpus
        .plan
        .models
        .items
        .first()
        .ok_or_else(|| lowering("the run model is absent"))?
        .name
        .clone();
    Ok(crate::hosted::render::HostedRendererFactory::new(
        corpus.registry.clone(),
        profile,
        model,
        tokenizer,
        apply_chat_template,
    ))
}

/// The scheduled route uses the default profile's authored streaming mode;
/// exact emission bodies retain any later materialization override.
pub fn hosted_renderer(
    corpus: &PreparedCorpus,
    tokenizer: Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    apply_chat_template: bool,
) -> Result<crate::hosted::render::HostedRenderer, EmbedError> {
    hosted_renderer_factory(corpus, tokenizer, apply_chat_template)?.build(None)
}

/// Where `turn`'s session marker lands: its recorded window's message patch.
/// `None` when live projection marks no message in this turn's Chat request
/// (a `system_*` marker on `raw_system` never reaches the Chat body).
fn marker_carrier(
    dataset: &crate::dataset::Dataset,
    conversation: Arc<crate::dataset::model::Conversation>,
    turn_index: usize,
    has_raw_system: bool,
    target: aiperf_core::model::exchange::cache_bust::CacheBustTarget,
) -> Result<Option<Arc<MarkerCarrier>>, EmbedError> {
    // Live projection gives raw_system precedence over an intrinsic message
    // patch. Chat then drops raw_system and its marker, so no message carrier
    // exists for these targets when the fully resolved window has raw_system.
    if has_raw_system
        && matches!(
            target,
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix
                | aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemSuffix
                | aiperf_core::model::exchange::cache_bust::CacheBustTarget::WarmupIsolationSystem
        )
    {
        return Ok(None);
    }
    let turn = conversation
        .turns
        .get(turn_index)
        .ok_or_else(|| lowering("message patch turn index is outside its retained conversation"))?;
    let store = dataset.segments().as_ref();
    let Some(position) =
        crate::dataset::request::message_patch_position(store, dataset.programs(), turn)
            .map_err(native)?
    else {
        return Ok(None);
    };
    let patch = turn
        .message_patch
        .ok_or_else(|| lowering("message patch position has no patch"))?;
    let literal = |handle: Option<aiperf_core::model::exchange::endpoint::Handle>| {
        handle.map_or(Ok(String::new()), |handle| {
            serde_json::from_slice::<String>(
                store
                    .bytes(store.view(handle).map_err(native)?)
                    .map_err(native)?,
            )
            .map_err(native)
        })
    };
    let context_mode = dataset.context_mode(&conversation);
    Ok(Some(Arc::new(MarkerCarrier {
        conversation,
        turn_index,
        context_mode,
        position,
        patch,
        before: literal(patch.before)?,
        after: literal(patch.after)?,
    })))
}

/// The host-visible facts of a prepared loop layout. Loop-timeline
/// milliseconds become integer nanoseconds, rounded.
pub fn loop_summary(layout: &crate::agentx::loop_layout::LoopLayout) -> crate::hosted::LoopSummary {
    let duration =
        |ms: f64| crate::hosted::SimDuration::from_nanos((ms * 1_000_000.0).round() as i64);
    crate::hosted::LoopSummary {
        lanes: layout.lanes().len() as u64,
        roots: layout.roots().len() as u64,
        loop_length: duration(layout.loop_ms()),
        slice: duration(layout.slice_ms()),
        burn_in: duration(layout.burn_in_ms()),
        ramp: duration(layout.ramp_ms()),
    }
}

/// The prepared execution state a [`crate::hosted::PreparedWorkload`] retains.
///
/// Immutable and shared: each participant builds a fresh body from it, and a
/// fork derives a new value rather than editing this one.
pub enum PreparedBody {
    /// A scheduled run, whose phase load a fork may overlay.
    Scheduled {
        run: Box<crate::hosted::scheduled::ScheduledRun>,
        prompts: Arc<PreparedPrompts>,
    },
    /// A graph run, whose phase policy a fork may overlay.
    Graph(Box<crate::hosted::graph_hosted::runtime::PreparedGraphRun>),
}

impl PreparedBody {
    /// A factory that builds one participant's fresh body.
    ///
    /// `scope` is the participant's own identity within this preparation; a
    /// scheduled run uses it to own an artifact subdirectory.
    pub fn factory(&self, scope: &str) -> crate::hosted::reactor::BodyFactory {
        match self {
            Self::Scheduled { run, prompts } => {
                let run = run.as_ref().clone().artifact_scope(scope.to_owned());
                let prompts = prompts.clone();
                crate::hosted::reactor::BodyFactory::single_use(move |clock, executor| {
                    executor.install_prompts(prompts.clone());
                    run.into_body(clock, executor)
                })
            }
            Self::Graph(run) => run.factory(),
        }
    }

    /// Whether any phase runs the adaptive controller and therefore writes
    /// per-participant artifacts.
    pub fn has_adaptive(&self) -> bool {
        match self {
            Self::Scheduled { run, .. } => run.has_adaptive(),
            // Hosted graph adaptive artifacts are refused during preparation.
            Self::Graph(_) => false,
        }
    }

    /// The lowered adaptive `maximum` of each adaptive phase of a scheduled run.
    #[cfg(any(test, feature = "test-util"))]
    pub fn adaptive_maxima(&self) -> Vec<f64> {
        match self {
            Self::Scheduled { run, .. } => run.adaptive_maxima(),
            Self::Graph(_) => Vec::new(),
        }
    }

    /// The same prepared state with `overlay` applied to its load.
    pub fn fork(&self, overlay: &crate::hosted::LoadOverlay) -> Result<Self, EmbedError> {
        match self {
            Self::Scheduled { run, prompts } => {
                let mut run = run.clone();
                run.apply_load(overlay)?;
                Ok(Self::Scheduled {
                    run,
                    prompts: prompts.clone(),
                })
            }
            Self::Graph(run) => Ok(Self::Graph(Box::new(run.fork(overlay)?))),
        }
    }
}

/// Bind only retained native input state. Sources are created after start,
/// while payload preparation and collision checks have already completed.
pub fn factory(
    corpus: PreparedCorpus,
    prompts: Arc<PreparedPrompts>,
) -> Result<PreparedBody, EmbedError> {
    let plan = corpus.plan;
    if matches!(&plan.dataset, HostedDataset::Graph(_)) {
        let graph = prompts
            .graph
            .clone()
            .ok_or_else(|| lowering("graph token preparation is absent"))?;
        return crate::hosted::graph_hosted::runtime::factory(plan, graph)
            .map(Box::new)
            .map(PreparedBody::Graph);
    }
    let interval = plan.server_metrics_interval_ns().map_err(native)?;
    let seed = plan.random_seed.unwrap_or(0);
    let model = plan
        .models
        .items
        .first()
        .map(|model| model.name.clone())
        .ok_or_else(|| lowering("the prepared run has no model"))?;
    let tokenizer = plan
        .prepared_tokenizer
        .clone()
        .ok_or_else(|| lowering("the prepared run has no tokenizer"))?;
    let HostedDataset::Linear(input) = plan.dataset else {
        return Err(EmbedError::Unsupported {
            what: "workload graph".into(),
            why: "scheduled hosting requires a canonical linear dataset".into(),
        });
    };
    let binding = input
        .resident_endpoint_binding
        .clone()
        .ok_or_else(|| lowering("the prepared dataset has no endpoint binding"))?;
    let mut hosted = crate::hosted::scheduled::ScheduledRun::new(seed)
        .artifact_dir(plan.artifact_dir)
        .authored_phase_indices(plan.authored_phase_indices);
    if let Some(interval) = interval {
        hosted = hosted.scrape_interval_ns(interval);
    }
    if plan.phases.iter().any(|phase| {
        matches!(
            phase,
            aiperf_core::protocol::protocol_dto::PhaseSpec::AgenticReplay { .. }
        )
    }) {
        let carrier = crate::phase_decision::agentic_replay::downcast_warmup_handoff_carrier(
            &input.warmup_handoff,
        )
        .ok_or_else(|| lowering("the agentic plan has no warmup handoff carrier"))?;
        hosted = hosted.agentic_inputs(crate::hosted::agentic::AgenticInputs {
            benchmark_id: plan.benchmark_id,
            trees: input.agentic_trees.clone(),
            lanes: input.agentic_lanes.clone(),
            cache_bust_target: input
                .agentic_cache_bust_target
                .ok_or_else(|| lowering("the agentic plan has no cache-bust target"))?,
            warmup_handoff: carrier,
        });
    }
    let samplers =
        Arc::new(crate::dataset::SamplerRegistry::with_builtin_strategies().map_err(native)?);
    for phase in plan.phases {
        let dataset = input.dataset.clone();
        let view = input.full_view();
        let binding = binding.clone();
        let model = model.clone();
        let tokenizer = tokenizer.clone();
        let samplers = samplers.clone();
        let default_output = input.default_output_tokens;
        let dataset_seed = input.random_seed.unwrap_or(seed);
        let ignore_delays = plan.ignore_trace_delays;
        let ends_on_truncation = input.end_conversation_on_truncation;
        // Validate the constructor before producing a Send workload. Later
        // construction uses exactly these immutable owners, not files or env.
        make_source(
            view.clone(),
            &binding,
            &model,
            default_output,
            dataset_seed,
            samplers.as_ref(),
            tokenizer.clone(),
            ignore_delays,
            ends_on_truncation,
        )
        .map_err(native)?;
        hosted = hosted.phase(
            phase,
            Arc::new(move |_| {
                match make_source(
                    view.clone(),
                    &binding,
                    &model,
                    default_output,
                    dataset_seed,
                    samplers.as_ref(),
                    tokenizer.clone(),
                    ignore_delays,
                    ends_on_truncation,
                ) {
                    Ok(source) => Box::new(source),
                    Err(error) => Box::new(FailedSource {
                        metadata: dataset
                            .conversations()
                            .iter()
                            .map(|c| c.metadata())
                            .collect(),
                        error: error.to_string(),
                    }),
                }
            }),
        );
    }
    Ok(PreparedBody::Scheduled {
        run: Box::new(hosted),
        prompts,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn make_source(
    view: crate::dataset::ResidentDatasetView,
    binding: &crate::input::dataset_input::ResidentDatasetEndpointBinding,
    model: &str,
    default_output: usize,
    seed: u64,
    samplers: &crate::dataset::SamplerRegistry,
    tokenizer: Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    ignore_delays: bool,
    ends_on_truncation: bool,
) -> anyhow::Result<crate::multiturn::NativeDatasetConversationSource> {
    Ok(
        crate::multiturn::NativeDatasetConversationSource::preferred_with_prepared_resolver(
            view,
            model,
            default_output,
            aiperf_core::rng::RngRoot::new(Some(seed)),
            samplers,
            binding.resolver()?,
        )?
        .with_response_tokenizer(tokenizer)
        .with_ignore_trace_delays(ignore_delays)
        .with_end_conversation_on_truncation(ends_on_truncation),
    )
}
pub struct FailedSource {
    pub metadata: Vec<crate::dataset::model::ConversationMetadata>,
    pub error: String,
}
impl crate::multiturn::ConversationSource for FailedSource {
    fn conversations(
        &self,
    ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_> {
        Box::new(self.metadata.iter())
    }
    fn next(
        &mut self,
        _: Option<String>,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::SampledSession> {
        anyhow::bail!("{}", self.error)
    }
    fn session_for(
        &self,
        _: &str,
        _: String,
    ) -> anyhow::Result<aiperf_core::dispatch::turn::SampledSession> {
        anyhow::bail!("{}", self.error)
    }
}

pub fn has_media(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Object(map) => {
            map.get("type")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|kind| {
                    matches!(
                        kind,
                        "image_url"
                            | "input_image"
                            | "image"
                            | "input_audio"
                            | "audio"
                            | "video_url"
                            | "video"
                    )
                })
                || map.values().any(has_media)
        }
        serde_json::Value::Array(items) => items.iter().any(has_media),
        _ => false,
    }
}
pub fn lowering(message: &str) -> EmbedError {
    EmbedError::Lowering(Box::new(std::io::Error::other(message.to_owned())))
}
pub fn native(error: impl std::fmt::Display) -> EmbedError {
    lowering(&error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_only_expansion_charges_the_corpus_before_allocating() {
        let mut expansion = LengthOnlyExpansion { remaining: 8 };
        assert_eq!(expansion.allocate(3).unwrap(), vec![0; 3]);
        for count in [6, u64::MAX] {
            assert!(matches!(expansion.allocate(count),
                Err(EmbedError::Unsupported { what, why })
                    if what == "length-only prompt expansion" && why.contains("input_tokens")));
            assert_eq!(expansion.remaining, 5, "refusal must not consume budget");
        }
        assert_eq!(expansion.allocate(5).unwrap(), vec![0; 5]);
        assert!(expansion.allocate(0).unwrap().is_empty());
        assert!(expansion.allocate(1).is_err());
    }

    #[test]
    fn prepared_prompt_lookup_borrows_the_session_and_keeps_turns_distinct() {
        let mut prompts = PreparedPrompts::default();
        let prepared = |id| PreparedTurn {
            prompt: PreparedPrompt::Tokens {
                ids: Arc::from([id]),
                provenance: PromptProvenance::fully_authored(
                    1,
                    PromptSource::Synthetic { seed: 7 },
                )
                .unwrap(),
            },
            hints: RequestHints::default(),
            prefer_materialized_body: false,
            marker: None,
        };
        prompts.turns.insert(
            "session".into(),
            BTreeMap::from([(0, prepared(11)), (1, prepared(22))]),
        );
        prompts
            .turns
            .insert("other".into(), BTreeMap::from([(0, prepared(33))]));
        for (session, turn, token) in [("session", 0, 11), ("session", 1, 22), ("other", 0, 33)] {
            let actual = prompts.get(session, turn).unwrap();
            let PreparedPrompt::Tokens { ids, .. } = &actual.prompt else {
                panic!("expected token prompt")
            };
            assert_eq!(ids.as_ref(), &[token]);
            assert!(std::ptr::eq(actual, prompts.get(session, turn).unwrap()));
        }
        assert!(prompts.get("missing", 0).is_err());
        assert!(prompts.get("session", 2).is_err());
    }

    /// A warmup-only message patch marks warmup requests alone; an all-phase
    /// patch marks profiling requests too.
    #[test]
    fn warmup_only_patches_leave_profiling_prompts_unmarked() {
        use crate::dataset::program_bindings::MessagePatchScope;
        use aiperf_core::model::exchange::credit::CreditPhase;
        assert!(!patch_applies(
            MessagePatchScope::WarmupOnly,
            CreditPhase::Profiling
        ));
        assert!(patch_applies(
            MessagePatchScope::WarmupOnly,
            CreditPhase::Warmup
        ));
        assert!(patch_applies(
            MessagePatchScope::All,
            CreditPhase::Profiling
        ));
    }
}
