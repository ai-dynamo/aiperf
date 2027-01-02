// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dataset-backed multi-turn conversation sourcing and prompt materialization.
//!
//! A [`ConversationSource`] samples
//! reusable templates, mints a distinct runtime correlation id for each session,
//! caps virtual-history sessions safely to the sampled template length, and
//! builds continuation turns. Static user messages live in the unified
//! `crate::multiturn::dataset` content-addressed `SegmentStore`; real assistant replies
//! are appended dynamically before the next user segment, preserving growing
//! multi-turn context without reserializing stored static messages.

use crate::dataset::request::{ReplyProvenance, reply_image_count};
use crate::timing::phase::{RetireError, RetireOutcome};
use aiperf_core::dispatch::turn::{
    PreparedTurnResponse, ReplyCapturePreparation, SessionValueBinding, TurnBuildOptions,
};
use aiperf_core::dispatch::turn::{
    RuntimeSessionBackend, SampledSession, StoredRawTokenIds, StoredTraceHashIds, TurnMetadata,
    TurnToSend,
};
use aiperf_core::endpoints::TurnMessageLowerer;
use aiperf_core::model::distributed::{ModuloWorkerGroupPartition, WorkerGroupPartition};
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::transport::ResponseCapture;
use aiperf_core::registry::registry_id::normalize_ident;
use aiperf_core::segment_store::body_plan::RequestBody;
use serde::{Deserialize, Serialize};

mod authored_turn;
pub mod cache_bust;
#[cfg(test)]
mod identity_tests;
mod materializer;
#[cfg(test)]
mod session_bindings_tests;
#[cfg(test)]
mod tree_owner_counter_tests;

pub use authored_turn::{AuthoredTurn, AuthoredTurnBackend, AuthoredTurnStamp, authored_turn};
pub use materializer::CreditMaterializer;

/// The dataset-authored input length of one materialized request.
///
/// Trace and raw-token turns carry the length their source recorded; every
/// other turn carries the composed count the dataset established at build
/// time (plus captured reply counts for continuations). This is the only
/// input length available before the request is sent: request
/// materialization never tokenizes, synthesizes text from hash ids, or
/// serializes a body to count it. Consumers that need the client ISL of the
/// exact sent body receive it after the response through
/// `RequestObserver::on_input_tokens`.
fn authored_input_tokens(
    timing: &TurnMetadata,
    materialized: &crate::dataset::MaterializedRequest,
) -> anyhow::Result<Option<u64>> {
    if timing.trace_hash_ids.is_some() || materialized.raw_token_ids.is_some() {
        return u64::try_from(timing.input_length)
            .map(Some)
            .map_err(|_| anyhow::anyhow!("authored trace input count exceeds u64"));
    }
    // Absence is retained: a composed count of zero is not an
    // absent count, and an absent count is not zero.
    Ok(materialized.input_tokens)
}

/// Reusable conversation template loaded from a dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConversationMetadata {
    /// Stable template id. Runtime sessions mint separate correlation ids.
    pub conversation_id: String,
    /// Ordered turns in this conversation.
    pub turns: Vec<TurnMetadata>,
}

/// One conversation's canonical per-turn request bodies, generated up front from
/// the resident dataset for a pure `inputs.json` export.
///
/// The session id is the authored conversation id. For multi-turn
/// conversations each payload formats only its authored turn, matching Python;
/// single-turn contexts retain the materialized dispatch body (see
/// [`NativeDatasetConversationSource::materialize_input_payloads`]).
#[derive(Clone, Debug)]
pub struct UpFrontInputSession {
    /// Authored conversation id shared with `SampledSession::conversation_id`.
    pub session_id: String,
    /// One canonical request body per turn, ordered by turn index.
    pub payloads: Vec<bytes::Bytes>,
}

/// One coordinator-local prepared binding selected for request materialization.
pub struct ResolvedPreparedEndpoint<'a> {
    /// Stable identity carried to the execution worker.
    pub reference: aiperf_core::model::exchange::credit::PreparedEndpointReference,
    /// Coordinator-local binding used to build the exact request body.
    pub endpoint: &'a dyn aiperf_core::endpoints::PreparedEndpoint,
}

/// Open selection seam for prepared dataset endpoint overrides.
///
/// [`PreparedEndpointTableResolver`] provides local online resolution without
/// coupling session, scheduling, or dispatch code to table lookup.
pub trait PreparedTurnEndpointResolver: std::fmt::Debug {
    /// Resolve an authored per-turn endpoint name, or the run default when
    /// absent, to one dense prepared binding.
    fn resolve(&self, name: Option<&str>) -> anyhow::Result<ResolvedPreparedEndpoint<'_>>;

    /// Whether turns of one authored context window may dispatch under more
    /// than one endpoint representation.
    ///
    /// Capture normally lowers a completed reply once against the endpoint
    /// that produced it and may then drop its composed content. A resolver that
    /// can select a different representation for a later turn in the same
    /// window must answer `true`, so capture retains the semantic reply for the
    /// destination dialect. The default is `true` for any open implementation;
    /// [`PreparedEndpointTableResolver`] is the one stock resolver that
    /// registers a single profile's names and opts into same-representation
    /// lowering.
    fn may_switch_representation(&self) -> bool {
        true
    }
}

/// Every prepared resolver also supplies dataset program lowering, so compiled
/// requests and their accounting use each turn's actual bound endpoint.
///
/// `TurnEndpointLookup` is owned by `crate::dataset`, so the orphan rule
/// forbids a blanket `impl<T: PreparedTurnEndpointResolver>`. The erased form
/// is what every caller actually passes to
/// [`Dataset::lower_programs`](crate::dataset::Dataset::lower_programs),
/// and `dyn PreparedTurnEndpointResolver` is local, so the impl stands.
impl crate::dataset::TurnEndpointLookup for dyn PreparedTurnEndpointResolver + '_ {
    fn endpoint_for(
        &self,
        name: Option<&str>,
    ) -> Option<&dyn aiperf_core::endpoints::PreparedEndpoint> {
        self.resolve(name).ok().map(|resolved| resolved.endpoint)
    }
}

/// Thread-local or shareable ownership of a prepared endpoint table.
///
/// Ordinary resolver/session stacks stay `Rc`-local. Scheduled resident
/// bindings use the `Arc` form solely to carry their already-prepared immutable
/// table across shard spawn boundaries.
enum PreparedEndpointTableHandle {
    Local(std::rc::Rc<aiperf_core::endpoints::PreparedEndpointTable>),
    Shared(std::sync::Arc<aiperf_core::endpoints::PreparedEndpointTable>),
}

impl PreparedEndpointTableHandle {
    fn get(&self) -> &aiperf_core::endpoints::PreparedEndpointTable {
        match self {
            Self::Local(table) => table,
            Self::Shared(table) => table,
        }
    }
}

/// Dense-table prepared endpoint resolver used by local online execution.
pub struct PreparedEndpointTableResolver {
    table: PreparedEndpointTableHandle,
    default: aiperf_core::model::exchange::credit::PreparedEndpointReference,
    named: std::collections::HashMap<
        String,
        aiperf_core::model::exchange::credit::PreparedEndpointReference,
    >,
}

impl std::fmt::Debug for PreparedEndpointTableResolver {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut names = self.named.keys().collect::<Vec<_>>();
        names.sort_unstable();
        formatter
            .debug_struct("PreparedEndpointTableResolver")
            .field("default", &self.default)
            .field("names", &names)
            .finish_non_exhaustive()
    }
}

impl PreparedEndpointTableResolver {
    /// Bind one default endpoint and all descriptor aliases to a thread-local
    /// prepared table.
    pub fn single(
        table: std::rc::Rc<aiperf_core::endpoints::PreparedEndpointTable>,
        default: aiperf_core::model::exchange::credit::PreparedEndpointReference,
    ) -> anyhow::Result<Self> {
        Self::from_table(PreparedEndpointTableHandle::Local(table), default)
    }

    /// Bind a scheduled resident dataset to the exact immutable table used for
    /// its preparation. The resulting resolver remains thread-local (`Rc`).
    pub fn shared(
        table: std::sync::Arc<aiperf_core::endpoints::PreparedEndpointTable>,
        default: aiperf_core::model::exchange::credit::PreparedEndpointReference,
    ) -> anyhow::Result<Self> {
        Self::from_table(PreparedEndpointTableHandle::Shared(table), default)
    }

    fn from_table(
        table: PreparedEndpointTableHandle,
        default: aiperf_core::model::exchange::credit::PreparedEndpointReference,
    ) -> anyhow::Result<Self> {
        let endpoint = table.get().get(default.key)?;
        if endpoint.descriptor().id != default.endpoint_id.as_str() {
            anyhow::bail!(
                "prepared endpoint key {} contains {:?}, expected {:?}",
                default.key.index(),
                endpoint.descriptor().id,
                default.endpoint_id.as_str()
            );
        }
        // Only the default endpoint's own id and aliases are registered, so a
        // per-turn override can name this endpoint or fail — it can never route a
        // turn to a *different* dialect. That is what lets capture lower a reply
        // once here and drop its composed content, knowing the only formatter
        // that will ever see the reply splices `lowered` verbatim. A resolver
        // that registers other prepared profiles must report
        // `may_switch_representation` so capture keeps dialect-neutral content
        // instead.
        let mut named = std::collections::HashMap::new();
        for name in std::iter::once(endpoint.descriptor().id)
            .chain(endpoint.descriptor().aliases.iter().copied())
        {
            named.insert(normalize_endpoint_name(name), default.clone());
        }
        Ok(Self {
            table,
            default,
            named,
        })
    }
}

impl PreparedTurnEndpointResolver for PreparedEndpointTableResolver {
    fn resolve(&self, name: Option<&str>) -> anyhow::Result<ResolvedPreparedEndpoint<'_>> {
        let reference = match name {
            None => self.default.clone(),
            // An authored override is usually already the canonical spelling
            // (a descriptor id or alias, lowercase with underscores), which the
            // borrowed key matches directly. Only a non-canonical spelling pays
            // for building the normalized key, and the resolved entry is the
            // same either way.
            Some(name) => self
                .named
                .get(name)
                .or_else(|| self.named.get(&normalize_endpoint_name(name)))
                .cloned()
                .ok_or_else(|| {
                    anyhow::anyhow!("dataset endpoint override {name:?} was not prepared")
                })?,
        };
        let endpoint = self.table.get().get(reference.key)?;
        if endpoint.descriptor().id != reference.endpoint_id.as_str() {
            anyhow::bail!(
                "prepared endpoint key {} contains {:?}, expected {:?}",
                reference.key.index(),
                endpoint.descriptor().id,
                reference.endpoint_id.as_str()
            );
        }
        Ok(ResolvedPreparedEndpoint {
            reference,
            endpoint,
        })
    }

    fn may_switch_representation(&self) -> bool {
        // Every registered name maps to the one default profile, so a later
        // turn cannot select another representation in this window.
        false
    }
}

fn normalize_endpoint_name(name: &str) -> String {
    normalize_ident(name).replace('/', "_")
}

/// Text content of a message-shaped assistant payload, or `None` when it
/// carries tool calls, media, or any dialect-specific item.
///
/// A switching resolver turns this text into dialect-neutral typed content so
/// every later representation renders it; anything else keeps its produced
/// raw shape and is refused at dispatch under another representation.
fn neutral_assistant_text(message: &serde_json::Value) -> Option<String> {
    let object = message.as_object()?;
    // Conversion changes the wire, so only a message whose fields are either
    // semantic text or provider response-envelope metadata is eligible. Tool
    // calls, media, names, refusals, non-empty annotations and vendor items
    // keep their produced representation.
    if object
        .keys()
        .any(|key| !matches!(key.as_str(), "id" | "type" | "role" | "status" | "content"))
    {
        return None;
    }
    if !matches!(object.get("id"), None | Some(serde_json::Value::String(_)))
        || !matches!(
            object.get("status"),
            None | Some(serde_json::Value::String(_))
        )
    {
        return None;
    }
    match object.get("role").and_then(serde_json::Value::as_str) {
        None | Some("assistant") => {}
        Some(_) => return None,
    }
    match object.get("type").and_then(serde_json::Value::as_str) {
        None | Some("message") => {}
        Some(_) => return None,
    }
    match object.get("content")? {
        serde_json::Value::String(text) => Some(text.clone()),
        // One text part is exactly what typed content renders back as a
        // string. Multiple parts have boundaries a string would flatten.
        serde_json::Value::Array(parts) if parts.len() == 1 => {
            let part = parts[0].as_object()?;
            if part
                .keys()
                .any(|key| !matches!(key.as_str(), "type" | "text" | "annotations" | "logprobs"))
            {
                return None;
            }
            // Empty annotations and logprobs are envelope metadata; any content
            // there is semantic and must survive as the produced raw item.
            for metadata in ["annotations", "logprobs"] {
                let empty = match part.get(metadata) {
                    None => true,
                    Some(serde_json::Value::Array(values)) => values.is_empty(),
                    Some(_) => false,
                };
                if !empty {
                    return None;
                }
            }
            let kind = part.get("type")?.as_str()?;
            if !matches!(kind, "text" | "input_text" | "output_text") {
                return None;
            }
            Some(part.get("text")?.as_str()?.to_owned())
        }
        _ => None,
    }
}

/// Scheduled preparation of one mutable dataset before it becomes resident.
///
/// This seam lets the public preparation path be instrumented without giving
/// sources or workers any mutable access to the published dataset.
pub trait ResidentDatasetLowerer {
    /// Lower endpoint-specific messages and cache all static request data.
    ///
    /// `timing` is an optional dataset-load recorder; when present, the lowerer
    /// reports the dominant preparation phases to it. It changes no lowering
    /// behavior.
    ///
    /// `has_warmup_phase` says whether the run that will consume this dataset
    /// plans a warmup phase. A run without one never reads warmup programs, so
    /// the lowerer may skip compiling them; `true` is always correct.
    fn lower(
        &self,
        dataset: &mut crate::dataset::Dataset,
        endpoint_resolver: &dyn PreparedTurnEndpointResolver,
        primary_model_name: &str,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
        has_warmup_phase: bool,
    ) -> anyhow::Result<()>;
}

/// Native scheduled lowerer used by production execution.
#[derive(Debug, Default)]
pub struct StaticResidentDatasetLowerer;

impl ResidentDatasetLowerer for StaticResidentDatasetLowerer {
    fn lower(
        &self,
        dataset: &mut crate::dataset::Dataset,
        endpoint_resolver: &dyn PreparedTurnEndpointResolver,
        primary_model_name: &str,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
        has_warmup_phase: bool,
    ) -> anyhow::Result<()> {
        endpoint_resolver.resolve(None)?;
        dataset
            .lower_programs_with_timing(
                endpoint_resolver,
                primary_model_name,
                timing,
                has_warmup_phase,
            )
            .map_err(|error| anyhow::anyhow!("failed to lower request programs: {error}"))
    }
}

/// Native scheduled lowerer used by all non-instrumented callers.
pub static DEFAULT_RESIDENT_DATASET_LOWERER: StaticResidentDatasetLowerer =
    StaticResidentDatasetLowerer;

/// Bind one scheduled dataset to its prepared endpoint before it becomes resident.
///
/// The caller owns the only mutable dataset until this function succeeds. Once
/// returned, every scheduled consumer receives the same immutable allocation.
pub fn prepare_resident_dataset(
    dataset: crate::dataset::Dataset,
    endpoint_resolver: &dyn PreparedTurnEndpointResolver,
    primary_model_name: &str,
    lowerer: &dyn ResidentDatasetLowerer,
) -> anyhow::Result<std::sync::Arc<crate::dataset::Dataset>> {
    prepare_resident_dataset_with_timing(
        dataset,
        endpoint_resolver,
        primary_model_name,
        lowerer,
        None,
        true,
    )
}

/// Bind one scheduled dataset, reporting preparation phases to `timing`.
///
/// Identical to [`prepare_resident_dataset`]; the recorder is only observed.
/// `has_warmup_phase` may skip the warmup program pass for a run that has no
/// warmup phase; see [`ResidentDatasetLowerer::lower`].
pub fn prepare_resident_dataset_with_timing(
    mut dataset: crate::dataset::Dataset,
    endpoint_resolver: &dyn PreparedTurnEndpointResolver,
    primary_model_name: &str,
    lowerer: &dyn ResidentDatasetLowerer,
    timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    has_warmup_phase: bool,
) -> anyhow::Result<std::sync::Arc<crate::dataset::Dataset>> {
    lowerer.lower(
        &mut dataset,
        endpoint_resolver,
        primary_model_name,
        timing,
        has_warmup_phase,
    )?;
    Ok(std::sync::Arc::new(dataset))
}

/// Declared custody of a source's emitted identities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentityBasis {
    /// Every newly emitted identity is claimed in the composition's shared mint.
    RunWide,
    /// Explicit local scope for direct consumers, never admitted by hosted composition.
    LocalDeclared,
}

/// A source has not declared how it participates in run-wide identity custody.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdentityConfigRequired {
    /// Concrete source implementation that must supply configuration.
    pub source_type: &'static str,
}

impl std::fmt::Display for IdentityConfigRequired {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "identity configuration required for {}",
            self.source_type
        )
    }
}
impl std::error::Error for IdentityConfigRequired {}

/// Source seam for sampling sessions and materializing continuation turns.
///
/// Dataset-backed, generated, remote, or mmap sources can implement this trait;
/// timing workloads never branch on a concrete loader kind.
pub trait ConversationSource {
    /// Configure run-wide identity from the resolved run, independently of the
    /// dataset sampling RNG. Unconfigured implementations refuse explicitly.
    fn configure_identity(
        &mut self,
        _seed: u64,
        _phase_scope: &str,
        _mint: std::rc::Rc<std::cell::RefCell<aiperf_core::dispatch::identity::IdentityMint>>,
    ) -> Result<IdentityBasis, IdentityConfigRequired> {
        Err(IdentityConfigRequired {
            source_type: std::any::type_name::<Self>(),
        })
    }

    /// Declared identity custody, absent until explicitly implemented.
    fn identity_basis(&self) -> Option<IdentityBasis> {
        None
    }

    /// Release the identity binding retained for a conversation that has
    /// ended. Callers that never retain one need no state, so the default is a
    /// no-op; a source that binds a coordinate per label must drop it here or
    /// the binding outlives the conversation.
    fn retire_conversation_identity(&self, _correlation_id: &str) {}

    /// The composition-assigned phase identity; local consumers declare theirs.
    fn identity_phase_scope(&self) -> &str {
        "local-declared"
    }

    /// Absolute worker/lane owning this source's ordinary session draws.
    fn identity_lane(&self) -> u64 {
        0
    }

    /// Effective identity seed (not an entropy-backed sampling stream).
    fn identity_seed(&self) -> u64 {
        0
    }

    /// Run-wide duplicate detector, shared with coordinate-owning schedulers.
    fn identity_mint(
        &self,
    ) -> Option<std::rc::Rc<std::cell::RefCell<aiperf_core::dispatch::identity::IdentityMint>>>
    {
        None
    }

    /// Phase-owned marker allocation, absent for externally issued credits and
    /// sources without ordinary scheduled cache-bust policy.
    fn cache_bust_phase(&self) -> Option<cache_bust::RunScopedMarkers> {
        None
    }

    /// Whether this run ends a multi-turn conversation as soon as one of its
    /// turns is truncated at the output-token cap
    /// (`--end-conversation-on-truncation`).
    ///
    /// Resolved once from the dataset configuration; see
    /// [`ends_conversation_on_truncation`] for the per-reply decision.
    fn end_conversation_on_truncation(&self) -> bool {
        false
    }

    /// Metadata in this source's enumeration view.
    fn conversations(
        &self,
    ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_>;

    /// Metadata in the population this source can actually draw.
    fn sampled_conversations(
        &self,
    ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_> {
        self.conversations()
    }

    /// Align the sampler so the next root-session pass covers every root once.
    /// `phase_draw_base` is the run-global cursor shared by every shard.
    fn start_full_pass(&mut self, _phase_draw_base: u64) -> anyhow::Result<()> {
        Ok(())
    }

    /// Sample the next runtime session, optionally using a caller-supplied
    /// correlation id (user-centric uses the monotonically assigned user id).
    fn next(&mut self, x_correlation_id: Option<String>) -> anyhow::Result<SampledSession>;

    /// Whether [`Self::next_at_position`] really addresses absolute corpus
    /// positions rather than degrading to [`Self::next`].
    ///
    /// A caller that owns its own globally ordered position sequence must probe
    /// this before relying on the mapping: a source with no closed-form
    /// position addressing answers `false` and keeps its own draw cursor.
    fn is_position_addressed(&self) -> bool {
        false
    }

    /// Draw the conversation at absolute corpus `position`, leaving this
    /// source's own draw cursor untouched.
    ///
    /// The caller owns the position and identity-generation sequences, so
    /// advancing either cursor here would double-advance it. The default
    /// ignores both and defers to [`Self::next`], which is why callers must
    /// gate on [`Self::is_position_addressed`].
    fn next_at_position(
        &mut self,
        position: u64,
        x_correlation_id: Option<String>,
        identity_generation: u64,
    ) -> anyhow::Result<SampledSession> {
        let _ = (position, identity_generation);
        self.next(x_correlation_id)
    }

    /// Build a runtime session for a specific template. Fixed-schedule replay
    /// uses this instead of the sampler so every trace entry is replayed once.
    fn session_for(
        &self,
        conversation_id: &str,
        x_correlation_id: String,
    ) -> anyhow::Result<SampledSession>;

    /// Admit a strategy-selected root without consuming a sampler draw.
    /// Continuations and worker reconstruction must use `session_for` instead.
    fn root_session_for(
        &self,
        conversation_id: &str,
        x_correlation_id: String,
    ) -> anyhow::Result<SampledSession> {
        self.session_for(conversation_id, x_correlation_id)
    }

    /// Release caller-owned marker identity when its runtime session retires.
    fn release_marker(&self, _x_correlation_id: &str) {}

    /// Drop any session this source retains for `x_correlation_id`, so the
    /// next [`Self::session_for`] builds a fresh one from the dataset. A caller
    /// that rebuilds independent turns by identity (controller-routed agentic
    /// replay nodes) releases around each build. Sources that retain nothing
    /// keep the no-op default.
    fn release_session(&self, _x_correlation_id: &str) {}

    /// Generate every conversation's canonical per-turn request bodies up front for a
    /// pure `inputs.json` export, or `None` when this source cannot reproduce them
    /// without dispatching (the caller then keeps the during-run capture path).
    ///
    /// The default is `None` (unsupported); the dataset-backed
    /// [`NativeDatasetConversationSource`] overrides it (see
    /// [`NativeDatasetConversationSource::materialize_input_payloads`]).
    fn materialize_input_payloads(&self) -> anyhow::Result<Option<Vec<UpFrontInputSession>>> {
        Ok(None)
    }

    /// Metadata for the turn after `turn`, with a checked out-of-range error.
    fn next_turn_metadata(&self, turn: &TurnToSend) -> anyhow::Result<TurnMetadata> {
        turn.session.next_metadata(turn.turn_index)
    }

    /// Prepare reply accounting before borrowing the source to mutate a session.
    /// The returned future owns its inputs and may be awaited without retaining
    /// the issuer's source borrow.
    fn prepare_reply_capture(
        &self,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
        response: aiperf_core::model::exchange::credit::TurnResponse,
    ) -> ReplyCapturePreparation {
        if self.defers_turn_bodies() || credit.is_final_turn() || !response.needs_capture_count() {
            return ReplyCapturePreparation::ready(response);
        }
        match self.session_for(&credit.conversation_id, credit.x_correlation_id.clone()) {
            Ok(session) => session.backend.prepare_reply_capture(response),
            Err(error) => ReplyCapturePreparation::failed(error),
        }
    }

    /// Whether workers own continuation bodies and reply capture for this source.
    fn defers_turn_bodies(&self) -> bool {
        false
    }

    /// Build the continuation after `turn`, splicing `response_text` into its
    /// growing prompt. Returns `None` for a final turn. Reply counts must be
    /// supplied by the sink or awaited through the session backend's
    /// `prepare_reply_capture` before this synchronous mutation.
    fn next_turn(
        &self,
        turn: &TurnToSend,
        response: PreparedTurnResponse,
        options: TurnBuildOptions,
    ) -> anyhow::Result<Option<TurnToSend>> {
        if turn.is_final_turn() {
            return Ok(None);
        }
        let options = TurnBuildOptions {
            cache_bust: aiperf_core::dispatch::turn::CacheBustBinding::Resolved(
                turn.cache_bust.as_ref(),
            ),
            ..options
        };
        let mut next = turn.session.build_next_turn(turn, response, options)?;
        // Chain the DAG identity forward (Python `TurnToSend.from_previous_credit`
        // copies `agent_depth`/`parent_correlation_id`/`root_correlation_id`):
        // every turn of a branch session carries the same lineage. The
        // accounting class chains the same way: Python derives it from
        // `agent_depth` for free; the explicit stamp chains explicitly.
        next.agent_depth = turn.agent_depth;
        next.parent_correlation_id = turn.parent_correlation_id.clone();
        next.root_correlation_id = turn.root_correlation_id.clone();
        next.cache_bust = turn.cache_bust.clone();
        next.accounting = turn.accounting;
        Ok(Some(next))
    }

    /// Build the continuation after the turn identified by `credit`, splicing
    /// any assistant content the turn produced into its growing prompt.
    /// Returns `None` for a final turn. Await [`Self::prepare_reply_capture`]
    /// first when the sink did not supply a usable reply count.
    ///
    /// A non-`Completed` terminal (cancelled, failed, rejected) still
    /// contributes a partial reply when it produced one. A terminal that
    /// produced no assistant content contributes nothing rather than an empty
    /// turn, for every terminal status; the one exception is the native-vLLM
    /// empty-token sentinel, an internal token-context span with an explicit
    /// zero completion count. The session continues in either case, matching
    /// [`next_turn`](Self::next_turn) and the documented product contract that
    /// a cancelled turn does not end its session.
    ///
    /// Uses the lightweight `IssuedCredit` so callers that only have the issued
    /// credit (not the full `TurnToSend`) can still materialize continuation turns.
    fn next_turn_by_id(
        &self,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
        response: PreparedTurnResponse,
        options: TurnBuildOptions,
    ) -> anyhow::Result<Option<TurnToSend>> {
        let options = TurnBuildOptions {
            cache_bust: aiperf_core::dispatch::turn::CacheBustBinding::Resolved(
                credit.cache_bust.as_ref(),
            ),
            ..options
        };
        if credit.turn_index + 1 >= credit.num_turns {
            return Ok(None);
        }
        let session = self.session_for(&credit.conversation_id, credit.x_correlation_id.clone())?;
        let mut next = session.backend.build_next_turn_at(
            &session,
            credit.turn_index + 1,
            credit.num_turns,
            response,
            options,
        )?;
        // Chain the DAG identity forward from the credit, matching
        // [`next_turn`](Self::next_turn) (Python
        // `TurnToSend.from_previous_credit`).
        next.agent_depth = credit.agent_depth;
        next.parent_correlation_id = credit.parent_correlation_id.clone();
        next.root_correlation_id = credit.root_correlation_id.clone();
        next.cache_bust = credit.cache_bust.clone();
        next.accounting = credit.accounting;
        Ok(Some(next))
    }

    /// Metadata for the turn after the turn identified by `credit`, with a
    /// checked out-of-range error. Takes the issued credit itself, like
    /// [`Self::next_turn_by_id`], so a caller holding one does not materialize
    /// an owned `CreditIdentity` per continuation.
    fn next_turn_metadata_by_id(
        &self,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
    ) -> anyhow::Result<TurnMetadata> {
        let session = self.session_for(&credit.conversation_id, credit.x_correlation_id.clone())?;
        session.next_metadata(credit.turn_index)
    }
}

/// Whether `outcome` ends its conversation early because the server truncated
/// the reply at the output-token cap.
///
/// Follow-up prompts assume a complete prior answer, so once a turn is cut off
/// the remaining turns would be measured off-distribution. Mirrors the oracle's
/// `Worker._detect_ended_on_truncation`
/// (`worker.py`): the dataset must enable it, DAG
/// children are excluded (their lifecycle belongs to the branch orchestrator),
/// the final turn is excluded (nothing would be skipped), and an errored reply
/// is never a truncation.
pub fn ends_conversation_on_truncation(
    enabled: bool,
    credit: &aiperf_core::model::exchange::credit::IssuedCredit,
    outcome: &aiperf_core::model::exchange::measure::TurnDispatchOutcome,
) -> bool {
    enabled
        && credit.agent_depth == 0
        && !credit.is_final_turn()
        // A cancelled turn is not a truncation: its stream may already have
        // latched a finish reason before the cancellation landed.
        && outcome.terminal == aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
        && outcome.completion_error != aiperf_core::model::exchange::measure::CompletionError::Present
        && outcome.is_truncated()
}

/// Turns this conversation will never send once `credit`'s reply ends it.
///
/// The authored remainder of the session, excluding the truncated turn itself
/// (which is still measured).
pub fn turns_skipped_on_truncation(
    credit: &aiperf_core::model::exchange::credit::IssuedCredit,
) -> u64 {
    credit.num_turns.saturating_sub(credit.turn_index + 1) as u64
}

#[derive(Clone)]
enum NativeSessionEndpoint {
    Prepared {
        primary_model_name: String,
        endpoint_resolver: std::rc::Rc<dyn PreparedTurnEndpointResolver>,
    },
}

impl std::fmt::Debug for NativeSessionEndpoint {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Prepared {
                primary_model_name,
                endpoint_resolver,
            } => formatter
                .debug_struct("PreparedSessionEndpoint")
                .field("primary_model_name", primary_model_name)
                .field("endpoint_resolver", endpoint_resolver)
                .finish_non_exhaustive(),
        }
    }
}

#[derive(Clone)]
struct NativeSessionIdentity {
    seed: u64,
    lane: u64,
    generation: u64,
    occurrence: u64,
    request_phases: std::rc::Rc<[String; 2]>,
    mint: std::rc::Rc<std::cell::RefCell<aiperf_core::dispatch::identity::IdentityMint>>,
}

impl NativeSessionIdentity {
    fn request(
        &self,
        template: &str,
        position: usize,
        options: TurnBuildOptions,
    ) -> anyhow::Result<uuid::Uuid> {
        if let Some(id) = options.request_id {
            return Ok(id);
        }
        // Explicit spellings, not a `Debug` rendering: the phase label is part
        // of the minted identity, so `Warmup`/`Profiling` must be stable text.
        let phase = match options.phase {
            aiperf_core::model::exchange::credit::CreditPhase::Warmup => &self.request_phases[0],
            aiperf_core::model::exchange::credit::CreditPhase::Profiling => &self.request_phases[1],
        };
        Ok(self.mint.borrow_mut().mint(
            aiperf_core::dispatch::identity::IdentityKind::Request,
            aiperf_core::dispatch::identity::IdentityCoordinates {
                seed: self.seed,
                phase,
                template,
                lane: self.lane,
                lane_generation: self.generation,
                occurrence: self.occurrence,
                session_position: position as u64,
                attempt: 0,
            },
        )?)
    }
}

#[derive(Clone)]
struct NativeSessionBackend {
    identity: NativeSessionIdentity,
    cache_bust: Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker>,
    /// Whether the run's resolved request projections suffix media UUIDs.
    cache_bust_media_uuids: bool,
    /// Conversation-walking state, built on first use.
    ///
    /// Constructing it reads the conversation out of the dataset, which is real
    /// per-request work on the issuer — and an identity-only credit never needs
    /// it, because `build_deferred_turn_at` reads authored metadata and leaves
    /// the walking to the worker that materializes. Lazy so the deferred path
    /// does not pay for state it will never touch.
    session: std::cell::RefCell<Option<crate::dataset::ConversationSession>>,
    /// Realization-local values installed before lazy cursor construction.
    session_values: std::cell::RefCell<
        std::collections::BTreeMap<aiperf_core::segment_store::program::SpliceKey, bytes::Bytes>,
    >,
    /// The original authored position the session walks.
    resident_position: crate::dataset::ResidentPosition,
    /// Immutable live-history policy, resolved once when this backend is built.
    allows_response_chaining: bool,
    view: crate::dataset::ResidentDatasetView,
    session_id: crate::dataset::model::SessionId,
    endpoint: NativeSessionEndpoint,
    materializer: std::sync::Arc<dyn crate::dataset::RequestMaterializer>,
    response_tokenizer: std::sync::Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    segments: std::sync::Arc<dyn aiperf_core::segment_store::SegmentStore>,
    default_output_tokens: usize,
    /// Scheduled gRPC leaves byte-native operation construction and response
    /// capture to its one worker-local materializer.
    defer_turn_bodies: bool,
    /// Run-owned timing projection; resident authored metadata stays unchanged.
    ignore_trace_delays: bool,
}

impl std::fmt::Debug for NativeSessionBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeSessionBackend")
            .field("conversation_id", &self.meta().conversation_id)
            .field("turns", &self.meta().turns.len())
            .finish()
    }
}

impl RuntimeSessionBackend for NativeSessionBackend {
    fn bind_session_value(
        &self,
        key: aiperf_core::segment_store::program::SpliceKey,
        value: &[u8],
    ) -> anyhow::Result<SessionValueBinding> {
        let Some(policy) = self.view.session_text_value(self.resident_position, key) else {
            return Ok(SessionValueBinding::Unused);
        };
        policy.validate(value)?;
        let mut values = self.session_values.borrow_mut();
        if let Some(existing) = values.get(&key) {
            anyhow::ensure!(
                existing.as_ref() == value,
                "session scalar cannot be rebound"
            );
            return Ok(SessionValueBinding::Bound);
        }
        let value = bytes::Bytes::copy_from_slice(value);
        if let Some(session) = self.session.borrow_mut().as_mut() {
            session.bind_session_value(key, value.clone())?;
        }
        values.insert(key, value);
        Ok(SessionValueBinding::Bound)
    }

    fn bound_session_values(
        &self,
    ) -> Vec<(aiperf_core::segment_store::program::SpliceKey, Vec<u8>)> {
        self.session_values
            .borrow()
            .iter()
            .map(|(key, value)| (*key, value.to_vec()))
            .collect()
    }

    fn reformat_current_turn(
        &self,
        turn: &mut TurnToSend,
        options: TurnBuildOptions,
    ) -> anyhow::Result<()> {
        if turn.deferred_body {
            anyhow::ensure!(
                options.output_token_limit.is_none() && self.session_values.borrow().is_empty(),
                "identity-only materialization cannot carry session scalar or output-limit bindings"
            );
            turn.credit_phase = options.phase;
            return Ok(());
        }
        // The resident session already owns concrete sampled content and captured
        // replies. Reformat only: neither the sampler nor the walker advances.
        let formatted = self.format_current(
            &turn.session,
            turn.turn_index,
            turn.num_turns,
            turn.uuid,
            options,
        )?;
        turn.credit_phase = options.phase;
        turn.effective_model = formatted.effective_model;
        turn.input_length = formatted.input_length;
        turn.input_tokens = formatted.input_tokens;
        turn.max_output_tokens = formatted.max_output_tokens;
        turn.max_output_tokens_authored = formatted.max_output_tokens_authored;
        turn.request_body = formatted.request_body;
        turn.request_headers = formatted.request_headers;
        turn.request_parameters = formatted.request_parameters;
        turn.endpoint_path = formatted.endpoint_path;
        turn.endpoint = formatted.endpoint;
        turn.streaming = formatted.streaming;
        turn.audio_duration_seconds = formatted.audio_duration_seconds;
        turn.image_count = formatted.image_count;
        turn.num_choices = formatted.num_choices;
        turn.raw_token_ids = formatted.raw_token_ids;
        turn.generate = formatted.generate;
        Ok(())
    }

    fn prepare_reply_capture(
        &self,
        mut response: aiperf_core::model::exchange::credit::TurnResponse,
    ) -> ReplyCapturePreparation {
        if !self.allows_response_chaining || !response.needs_capture_count() {
            return ReplyCapturePreparation::ready(response);
        }
        let tokenizer = self.response_tokenizer.clone();
        ReplyCapturePreparation::pending(async move {
            // Continuation replays token IDs only when the assistant turn
            // carries them: a token-native reply (a failed or cancelled
            // stream, or a completed token-ID-only turn) accounts its exact
            // ID length, while a text replay is re-tokenized from its exact
            // text below. Supplementary IDs on a text reply do not switch it.
            let token_native_replay =
                response
                    .assistant_raw_messages
                    .as_ref()
                    .is_some_and(|messages| {
                        messages
                            .iter()
                            .any(|message| message.get("raw_token_ids").is_some())
                    })
                    || response
                        .assistant_message
                        .as_ref()
                        .is_some_and(|message| message.get("raw_token_ids").is_some());
            if (response.terminal
                != aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
                || token_native_replay)
                && let Some(tokens) = response.output_token_ids.as_ref().map(Vec::len)
            {
                // Token-native streams have no terminal usage. Their exact
                // IDs are the captured reply, so continuation accounting uses
                // their length rather than re-tokenizing text.
                response.client_completion_tokens = Some(
                    u64::try_from(tokens)
                        .map_err(|_| anyhow::anyhow!("assistant token count exceeds u64"))?,
                );
                return Ok(response);
            }
            // Metric counts omit empty text and swallow tokenizer errors.
            // Capture counts the exact replay text and preserves failures instead.
            let capture_text = if response.assistant_raw_messages.is_none() {
                response
                    .assistant_message
                    .as_ref()
                    .and_then(|message| message.get("content"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(response.text.as_str())
            } else {
                response.text.as_str()
            }
            .to_owned();
            let tokens =
                aiperf_core::tokenizers::tokenize_pool::count_reply_text(tokenizer, capture_text)
                    .await?;
            response.client_completion_tokens = Some(
                u64::try_from(tokens)
                    .map_err(|_| anyhow::anyhow!("assistant token count exceeds u64"))?,
            );
            Ok(response)
        })
    }

    fn allows_response_chaining(&self) -> bool {
        self.allows_response_chaining
    }

    fn has_walking_state(&self) -> bool {
        self.session.borrow().is_some()
    }

    fn available_turns(&self) -> usize {
        self.meta().turns.len()
    }

    fn build_first_turn(
        &self,
        owner: &SampledSession,
        max_turns: Option<usize>,
        options: TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        if self.defer_turn_bodies {
            self.build_deferred_turn_at(owner, 0, max_turns, options)
        } else {
            self.build_turn_at(owner, 0, max_turns, options)
        }
    }

    fn build_turn_at(
        &self,
        owner: &SampledSession,
        start_index: usize,
        max_turns: Option<usize>,
        options: TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        if self.meta().turns.is_empty() {
            anyhow::bail!("conversation {} has no turns", owner.conversation_id);
        }
        let num_turns = max_turns
            .unwrap_or(self.meta().turns.len())
            .min(self.meta().turns.len())
            .max(1);
        // Turn 0 uses the strictly sequential advance so the existing first-turn path
        // is unchanged; a non-zero frontier jump-resumes via `seek_to`.
        self.materialize(owner, start_index, num_turns, start_index != 0, options)
    }

    fn build_deferred_turn_at(
        &self,
        owner: &SampledSession,
        index: usize,
        max_turns: Option<usize>,
        options: TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        anyhow::ensure!(
            options.output_token_limit.is_none() && self.session_values.borrow().is_empty(),
            "identity-only materialization cannot carry session scalar or output-limit bindings"
        );
        let timing = self.turn_metadata(index)?;
        let num_turns = max_turns
            .unwrap_or(self.meta().turns.len())
            .min(self.meta().turns.len())
            .max(1);
        // The endpoint here is a routing placeholder: the worker resolves the
        // authoritative one (including any per-turn override) when it
        // materializes, because reading the override needs the session state
        // this path deliberately does not touch.
        let NativeSessionEndpoint::Prepared {
            endpoint_resolver, ..
        } = &self.endpoint;
        let selected = endpoint_resolver.resolve(None)?;
        let cache_bust = self.resolved_cache_bust(options.cache_bust);
        let (cache_bust_marker, cache_bust_target) =
            Self::cache_bust_export_fields(cache_bust.as_ref(), options.phase);
        Ok(TurnToSend {
            cache_bust,
            is_spawn: false,
            credit_phase: options.phase,
            uuid: self
                .identity
                .request(&owner.conversation_id, index, options)?,
            effective_model: None,
            conversation_id: owner.conversation_id.clone(),
            x_correlation_id: owner.x_correlation_id.clone(),
            request_correlation_id: owner.x_correlation_id.clone(),
            turn_index: index,
            num_turns,
            // Authored lengths, so the issuer's admission and arrival accounting
            // are identical to the materializing path; the worker overwrites
            // both with what it actually built.
            input_length: timing.input_length,
            input_tokens: self
                .meta()
                .turns
                .get(index)
                .and_then(|turn| turn.input_tokens),
            max_output_tokens: timing.max_output_tokens,
            // Placeholder: the worker overwrites this from what it actually
            // materializes (see the materializing path above), so the exact
            // value here is inert.
            max_output_tokens_authored: true,
            messages: Vec::new(),
            request_body: None,
            request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            request_parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            endpoint: TurnEndpoint::Prepared(selected.reference),
            streaming: false,
            audio_duration_seconds: None,
            image_count: None,
            num_choices: None,
            timestamp_ms: timing.timestamp_ms,
            delay_ms: timing.delay_ms,
            trace_hash_ids: None,
            raw_token_ids: None,
            data_policy: TurnDataPolicy::ordinary(),
            response_capture: ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            deferred_body: true,
            session: owner.clone(),
            // Suppression is an authored scheduling fact, even when dispatch
            // fails before any worker walks the session or builds its body.
            generate: self.view.authored_generate(self.resident_position, index),
            source_kind: timing.source_kind.clone(),
            replay_source: timing.replay_source.clone(),
            // Built with the root DAG defaults; the agentic replay workload
            // stamps real lineage onto sampled sessions after this build,
            // and a resumed stream's turns are stamped from the
            // handoff state.
            agent_depth: 0,
            parent_correlation_id: None,
            root_correlation_id: None,
            // Root-session accounting; agentic replay keeps it even on its
            // `agent_depth > 0` turns (a recorded divergence).
            accounting: TurnAccounting::Session,
            cache_bust_marker,
            cache_bust_target,
            outside_slice: false,
            slice_lane: None,
            output_token_limit_override: None,
            current_turn_boundary: None,
        })
    }

    fn next_metadata(&self, turn_index: usize) -> anyhow::Result<TurnMetadata> {
        self.turn_metadata(turn_index + 1)
    }

    fn build_next_turn(
        &self,
        owner: &SampledSession,
        current: &TurnToSend,
        response: PreparedTurnResponse,
        options: TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        // Delegate so the walk lives in exactly one place: a session fresh to
        // this worker (never walked — e.g. rebuilt from the sampled template
        // while the preceding turn was materialized elsewhere) must catch up
        // to `current.turn_index` before `materialize` steps it forward. Reply
        // capture depends on produced content, not terminal success
        // (same contract as `build_next_turn_at`).
        self.build_next_turn_at(
            owner,
            current.turn_index + 1,
            current.num_turns,
            response,
            options,
        )
    }

    fn build_next_turn_at(
        &self,
        owner: &SampledSession,
        index: usize,
        num_turns: usize,
        response: PreparedTurnResponse,
        options: TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        // Walk to `index - 1` and capture the reply when there is one,
        // releasing the walker borrow before calling materialize.
        //
        // The walk is not Completed-only: the session continues after every
        // terminal. Capture retains any assistant content a failed or
        // cancelled turn produced; a contentless terminal contributes no turn
        // (except the native-vLLM empty-token sentinel).
        // `materialize` steps with `advance_to`, which requires the walker at
        // `index - 1`. A fresh session — credit-only reconstruction via
        // `next_turn_by_id` — walks from 0 in every arm.
        let should_capture = response.response().terminal
            == aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
            || response.response().has_capturable_content();
        {
            let mut walker = self.walker()?;
            let session = &mut *walker;

            // If the session already has walking state (from a previous turn),
            // we must not re-walk from 0. The session's `current_turn` is the
            // last turn that was materialized, and we need to be at `index - 1`
            // to capture the response for that turn before advancing to `index`.
            let previous_turn = index.saturating_sub(1);
            let current_turn = session.current_turn();
            match current_turn {
                Some(current) if current == previous_turn => {
                    // Already at the right turn, just capture the response.
                }
                Some(current) if current < previous_turn => {
                    // Session is behind; advance sequentially to catch up.
                    for t in (current + 1)..=previous_turn {
                        session.advance_to(t)?;
                    }
                }
                Some(current) if current > previous_turn => {
                    // This should not happen with correct credit ordering.
                    anyhow::bail!(
                        "conversation {:?} session is at turn {} but trying to build turn {}",
                        session.conversation_id().as_str(),
                        current,
                        index
                    );
                }
                Some(_) => {
                    // Unreachable: all cases covered by guards above.
                }
                None => {
                    // Fresh session (no walking state yet); walk from 0 to previous_turn.
                    for t in 0..=previous_turn {
                        session.advance_to(t)?;
                    }
                }
            }

            if should_capture {
                self.capture_completed_reply(session, response)?;
            }
        }
        // Now materialize turn `index`. The session is already at `index - 1`, so
        // use `advance_to` to step to `index` (which is what `materialize` with
        // `jump = false` does).
        self.materialize(owner, index, num_turns, false, options)
    }
}

fn raw_assistant_message_has_content(message: &serde_json::Value) -> bool {
    let has_content = message.get("content").is_some_and(|content| match content {
        serde_json::Value::String(text) => !text.is_empty(),
        serde_json::Value::Array(parts) => parts.iter().any(|part| {
            part.get("text")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|text| !text.is_empty())
                || part
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|kind| {
                        !matches!(
                            kind,
                            "text" | "input_text" | "output_text" | "reasoning_text"
                        )
                    })
        }),
        serde_json::Value::Null => false,
        _ => true,
    });
    has_content
        || message
            .get("tool_calls")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|calls| !calls.is_empty())
        || message
            .get("raw_token_ids")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|ids| !ids.is_empty())
        || message
            .get("type")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|kind| kind != "message")
}

/// Whether a committed gRPC turn carries replayable content rather than only
/// an assistant role or an empty token-context sentinel.
fn committed_reply_has_content(reply: &aiperf_core::endpoints::models::Turn) -> bool {
    reply
        .raw_messages
        .as_ref()
        .is_some_and(|messages| messages.iter().any(raw_assistant_message_has_content))
        || reply
            .raw_token_ids
            .as_ref()
            .is_some_and(|ids| !ids.is_empty())
        || [&reply.texts, &reply.images, &reply.audios, &reply.videos]
            .into_iter()
            .flatten()
            .any(|media| media.contents.iter().any(|content| !content.is_empty()))
}

/// Capture an assistant reply produced by a gRPC sequence.
///
/// Shared by the worker path so the committed and streamed capture forms use
/// one lowering, neutralization and provenance rule. Terminal success is not a
/// capture precondition; the committed turn itself proves produced content.
fn capture_committed_reply(
    endpoint: &NativeSessionEndpoint,
    session: &mut crate::dataset::ConversationSession,
    response: aiperf_core::model::exchange::credit::TurnResponse,
    commit: Box<aiperf_core::endpoints::GrpcSequenceCommit>,
) -> anyhow::Result<()> {
    if !session.should_capture_response() {
        return Ok(());
    }
    let Some(mut reply) = commit.assistant_turn else {
        return Ok(());
    };
    if response.terminal != aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
        && !committed_reply_has_content(&reply)
    {
        return Ok(());
    }
    let tokens = response
        .completion_tokens
        .or(response.client_completion_tokens)
        .ok_or_else(|| {
            anyhow::anyhow!("reply capture requires a prepared assistant token count")
        })?;
    let endpoint_name = session.endpoint_override()?.map(str::to_string);
    let (resolved, may_switch) = match endpoint {
        NativeSessionEndpoint::Prepared {
            endpoint_resolver, ..
        } => (
            endpoint_resolver.resolve(endpoint_name.as_deref())?,
            endpoint_resolver.may_switch_representation(),
        ),
    };
    if !may_switch
        && let Some(lowerer) = aiperf_core::endpoints::ShapeLowerer::for_descriptor_id(
            resolved.endpoint.descriptor().id,
        )
    {
        reply.lowered = Some(lowerer.lower_turn(&reply)?);
    }
    if may_switch
        && let Some(messages) = &reply.raw_messages
        && messages.len() == 1
        && let Some(text) = neutral_assistant_text(&messages[0])
    {
        reply.raw_messages = None;
        reply.texts = vec![aiperf_core::endpoints::models::Media::new(vec![text])];
        reply.role = Some("assistant".into());
    }
    let provenance = if reply.raw_messages.is_none() && reply.lowered.is_none() {
        ReplyProvenance::Neutral
    } else {
        aiperf_core::endpoints::MessageRepresentation::for_descriptor_id(
            resolved.endpoint.descriptor().id,
        )
        .map_or(ReplyProvenance::Opaque, ReplyProvenance::Representation)
    };
    let images = reply_image_count(&reply, resolved.endpoint);
    session.capture_response_in(reply, tokens, images, provenance)?;
    Ok(())
}

impl NativeSessionBackend {
    fn resolve_response_chaining(
        view: &crate::dataset::ResidentDatasetView,
        position: crate::dataset::ResidentPosition,
    ) -> bool {
        matches!(
            view.context_mode_at(position),
            Some(
                crate::dataset::model::ConversationContextMode::DeltasWithoutResponses
                    | crate::dataset::model::ConversationContextMode::MessageArrayWithoutResponses
            )
        )
    }

    /// Capture any assistant content returned for the turn most recently
    /// materialized by this worker-local backend.
    fn record_completed_response(
        &self,
        response: PreparedTurnResponse,
        grpc_commit: Option<Box<aiperf_core::endpoints::GrpcSequenceCommit>>,
    ) -> anyhow::Result<()> {
        let mut walker = self.walker()?;
        let session = &mut *walker;
        let Some(commit) = grpc_commit else {
            return self.capture_completed_reply(session, response);
        };
        capture_committed_reply(&self.endpoint, session, response.into_response(), commit)
    }

    /// Lower one produced reply and hand it to `session`.
    ///
    /// Both continuation entry points route their capture through here, so the
    /// retained shape cannot differ between them. `raw_token_ids` in particular
    /// are what a [`TokenContextPolicy::CumulativeCaptured`] endpoint replays on
    /// the next turn, and are carried whether the endpoint put them on the
    /// message or the transport reported them on the response.
    ///
    /// The full ordered `assistant_raw_messages` turn is preferred over the
    /// singular `assistant_message` projection, so a multi-item Responses turn
    /// replays every retained item in order. A reply with no produced content
    /// is not captured at all, matching the oracle's empty plain-text fallback;
    /// the native-vLLM empty-token sentinel is the one deliberate exception.
    ///
    /// [`TokenContextPolicy::CumulativeCaptured`]: aiperf_core::endpoints::TokenContextPolicy::CumulativeCaptured
    ///
    /// Takes the session by reference rather than calling `walker()` itself:
    /// both callers already hold that `RefMut`, and borrowing it twice would
    /// panic.
    fn capture_completed_reply(
        &self,
        session: &mut crate::dataset::ConversationSession,
        response: PreparedTurnResponse,
    ) -> anyhow::Result<()> {
        let mut response = response.into_response();
        if response.terminal
            != aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
            && !response.has_capturable_content()
        {
            return Ok(());
        }
        if !session.should_capture_response() {
            return Ok(());
        }
        // Capture against the endpoint that produced this reply. A per-turn
        // override can select a non-default representation; lowering with the
        // default's shape would store wires for the wrong dialect. A resolver
        // that may switch later in the window retains semantic content instead.
        let endpoint_name = session.endpoint_override()?.map(str::to_string);
        let (resolved, may_switch) = match &self.endpoint {
            NativeSessionEndpoint::Prepared {
                endpoint_resolver, ..
            } => (
                endpoint_resolver.resolve(endpoint_name.as_deref())?,
                endpoint_resolver.may_switch_representation(),
            ),
        };
        let is_native_vllm = resolved.endpoint.descriptor().id == "vllm_grpc_generate";
        // Empty token IDs are internally significant for cumulative token
        // context even though response reduction intentionally omits them from
        // public token metrics. A native vLLM terminal with explicit zero
        // completion tokens is the only shape for which their absence means
        // that empty captured span.
        let is_empty_native_vllm_token_reply = is_native_vllm
            && response.assistant_message.is_none()
            && response.text.is_empty()
            && response.completion_tokens == Some(0)
            && response.output_token_ids.as_ref().is_none_or(Vec::is_empty);
        let needs_empty_native_vllm_token_ids =
            is_empty_native_vllm_token_reply && response.output_token_ids.is_none();
        // A resolver that may select another representation in this window
        // keeps the semantic reply so the destination dialect renders it.
        let lowerer = (!may_switch)
            .then(|| {
                aiperf_core::endpoints::ShapeLowerer::for_descriptor_id(
                    resolved.endpoint.descriptor().id,
                )
            })
            .flatten();
        let tokens = response
            .completion_tokens
            .or(response.client_completion_tokens)
            .ok_or_else(|| {
                anyhow::anyhow!("reply capture requires a prepared assistant token count")
            })?;
        // Native vLLM reduction deliberately retains its human-readable
        // content and generated IDs as separate typed response facts. Its
        // assistant JSON is an artifact shape, not continuation input: text
        // continuation lowering accepts only canonical typed text turns.
        // Normalize only the exact native mirror. Other vLLM raw messages stay
        // on the generic path so canonical continuation validation remains
        // fail-closed; other cumulative-capture endpoints likewise retain
        // their intentional raw-message semantics.
        // Compared structurally rather than against a freshly built
        // `serde_json::json!` value: constructing the expected object would
        // copy the whole reply text and allocate a map and two strings for
        // every captured reply of a native vLLM session. Object equality is
        // exactly "same key set, equal values", so these two predicates match
        // the same inputs.
        let is_native_vllm_assistant_mirror = is_native_vllm
            && response
                .assistant_message
                .as_ref()
                .and_then(serde_json::Value::as_object)
                .is_some_and(|message| {
                    message.len() == 2
                        && message.get("role").and_then(serde_json::Value::as_str)
                            == Some("assistant")
                        && message.get("content").and_then(serde_json::Value::as_str)
                            == Some(response.text.as_str())
                });
        // The full ordered assistant turn is what continuation replays. The
        // singular `assistant_message` is only the artifact/response-ID
        // projection; building the reply from it would drop every retained
        // item after the first replay-safe one (a completed Responses turn
        // `[message A, function_call B, message C]` would replay only A).
        let raw_messages = response.assistant_raw_messages.take().or_else(|| {
            response
                .assistant_message
                .take()
                .map(|message| vec![message])
        });
        let raw_token_ids = raw_messages.as_ref().and_then(|messages| {
            messages.iter().find_map(|message| {
                message
                    .get("raw_token_ids")
                    .and_then(serde_json::Value::as_array)
                    .map(|ids| {
                        ids.iter()
                            .filter_map(|id| id.as_u64().and_then(|id| u32::try_from(id).ok()))
                            .collect()
                    })
            })
        });
        let mut reply = if is_native_vllm_assistant_mirror {
            aiperf_core::endpoints::models::Turn {
                role: Some("assistant".into()),
                texts: vec![aiperf_core::endpoints::models::Media::new(vec![
                    response.text,
                ])],
                ..aiperf_core::endpoints::models::Turn::default()
            }
        } else if let Some(messages) = raw_messages {
            aiperf_core::endpoints::models::Turn {
                role: Some("assistant".into()),
                raw_messages: Some(messages),
                raw_token_ids,
                ..aiperf_core::endpoints::models::Turn::default()
            }
        } else {
            aiperf_core::endpoints::models::Turn {
                role: Some("assistant".into()),
                texts: vec![aiperf_core::endpoints::models::Media::new(vec![
                    response.text,
                ])],
                ..aiperf_core::endpoints::models::Turn::default()
            }
        };
        if is_empty_native_vllm_token_reply {
            // Empty IDs are an internal token-context sentinel, not a mixed
            // text/token recorded turn. Keeping `texts` empty preserves that
            // exact shape while the token-only lowerer retains strict mixed
            // representation rejection for authored history.
            reply.texts.clear();
        }
        // A switching resolver cannot rely on a foreign raw item: a text-only
        // message becomes dialect-neutral typed content, so whichever endpoint
        // formats a later turn renders it. Tool calls and media keep their raw
        // shape and are refused at dispatch under another representation.
        // Only one replayable plain-text item is convertible. Responses
        // reasoning and provider-tool items are not replayed, so they do not
        // make an otherwise portable answer dialect-specific; multiple
        // replayable items keep their raw shape so no item is silently dropped.
        let neutral_text = may_switch
            .then(|| {
                reply.raw_messages.as_ref().and_then(|messages| {
                    let mut replayable = messages.iter().filter(|message| {
                        !message
                            .get("type")
                            .and_then(serde_json::Value::as_str)
                            .is_some_and(aiperf_core::endpoints::is_replay_unsafe_output_item)
                    });
                    let message = replayable.next()?;
                    if replayable.next().is_some() {
                        return None;
                    }
                    neutral_assistant_text(message)
                })
            })
            .flatten();
        if let Some(text) = neutral_text {
            reply.raw_messages = None;
            reply.texts = vec![aiperf_core::endpoints::models::Media::new(vec![text])];
            reply.role = Some("assistant".into());
        }
        if reply.raw_token_ids.is_none() {
            reply.raw_token_ids = response
                .output_token_ids
                .or_else(|| needs_empty_native_vllm_token_ids.then_some(Vec::new()));
        }
        // A terminal that produced no assistant content contributes no turn:
        // the oracle's plain fallback returns `None` when `resp_text` is empty
        // (in its base endpoint), so an empty assistant
        // message must not be spliced into later context. The native-vLLM
        // empty-token sentinel above is the one deliberate exception: it is an
        // internal token-context span, not a visible assistant message (pinned ai-dynamo/aiperf @ 62510dc2b).
        if !is_empty_native_vllm_token_reply && !committed_reply_has_content(&reply) {
            return Ok(());
        }
        if let Some(lowerer) = &lowerer {
            reply.lowered = Some(lowerer.lower_turn(&reply)?);
        }
        // A lowered or raw reply is dialect-shaped; only typed content is
        // portable. Lowering can occur after neutralization for stock resolvers.
        let provenance = if reply.raw_messages.is_none() && reply.lowered.is_none() {
            ReplyProvenance::Neutral
        } else {
            aiperf_core::endpoints::MessageRepresentation::for_descriptor_id(
                resolved.endpoint.descriptor().id,
            )
            .map_or(ReplyProvenance::Opaque, ReplyProvenance::Representation)
        };
        // Count this reply's own image parts now, so a later turn's image count
        // stays known without inspecting its whole body.
        let images = reply_image_count(&reply, resolved.endpoint);
        session.capture_response_in(reply, tokens, images, provenance)?;
        Ok(())
    }

    /// This session's resident authored metadata.
    #[expect(
        clippy::expect_used,
        reason = "invariant: the resident session position is validated before backend construction"
    )]
    fn meta(&self) -> &crate::dataset::model::ConversationMetadata {
        self.view
            .metadata_at(self.resident_position)
            .expect("resident session position is validated before backend construction")
    }

    fn turn_metadata(&self, turn_index: usize) -> anyhow::Result<TurnMetadata> {
        let timing = self.meta().turns.get(turn_index).ok_or_else(|| {
            anyhow::anyhow!(
                "no turn {turn_index} in conversation {} (only {} turns exist)",
                self.meta().conversation_id,
                self.meta().turns.len()
            )
        })?;
        let conversation = self
            .view
            .conversation_at(self.resident_position)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "resident position {:?} has no conversation",
                    self.resident_position
                )
            })?;
        let authored = conversation.turns.get(turn_index).ok_or_else(|| {
            anyhow::anyhow!(
                "conversation {} has metadata for turn {turn_index} but no authored turn",
                self.meta().conversation_id
            )
        })?;
        Ok(TurnMetadata {
            timestamp_ms: timing.timestamp_ms,
            delay_ms: timing.delay_ms.filter(|_| !self.ignore_trace_delays),
            trace_hash_ids: timing.trace_hash_ids,
            prompt_text: String::new(),
            input_length: usize::try_from(timing.input_tokens.unwrap_or(0))
                .unwrap_or(usize::MAX)
                .max(1),
            max_output_tokens: authored
                .max_tokens
                .map(|tokens| tokens as usize)
                .unwrap_or(self.default_output_tokens),
            source_kind: authored.source_kind.clone(),
            replay_source: authored.replay_source.clone(),
        })
    }

    fn resolved_cache_bust(
        &self,
        binding: aiperf_core::dispatch::turn::CacheBustBinding<'_>,
    ) -> Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker> {
        match binding {
            aiperf_core::dispatch::turn::CacheBustBinding::Source => self.cache_bust.clone(),
            aiperf_core::dispatch::turn::CacheBustBinding::Resolved(marker) => marker.cloned(),
        }
    }

    fn cache_bust_export_fields(
        marker: Option<&aiperf_core::model::exchange::cache_bust::CacheBustMarker>,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> (Option<String>, Option<String>) {
        let text = marker
            .and_then(|marker| marker.text_for_phase(phase))
            .map(str::to_owned);
        let target = marker
            .filter(|_| text.is_some())
            .map(|marker| marker.target.as_snake_str().to_owned());
        (text, target)
    }

    fn resolved_media_digest(
        &self,
        marker: Option<&aiperf_core::model::exchange::cache_bust::CacheBustMarker>,
    ) -> Option<String> {
        if !self.cache_bust_media_uuids {
            return None;
        }
        marker
            .and_then(|marker| {
                aiperf_core::model::exchange::cache_bust::rid_digest(&marker.text)
                    .map(str::to_owned)
            })
            .or_else(|| {
                // Agentic replay binds its tree digest as session scalar zero
                // before the precompiled marker body is selected.
                let key = crate::dataset::program_bindings::session_value_key(0).ok()?;
                self.session_values
                    .borrow()
                    .get(&key)
                    .and_then(|value| std::str::from_utf8(value).ok())
                    .map(str::to_owned)
            })
    }

    /// Borrow the conversation-walking state, building it on first use.
    fn walker(&self) -> anyhow::Result<std::cell::RefMut<'_, crate::dataset::ConversationSession>> {
        let mut session = self.session.borrow_mut();
        if session.is_none() {
            let mut candidate = crate::dataset::ConversationSession::from_view(
                self.view.clone(),
                self.session_id.clone(),
            )?;
            for (key, value) in self.session_values.borrow().iter() {
                candidate.bind_session_value(*key, value.clone())?;
            }
            *session = Some(candidate);
        }
        std::cell::RefMut::filter_map(session, Option::as_mut)
            .map_err(|_| anyhow::anyhow!("the conversation session walker was not populated"))
    }

    fn materialize(
        &self,
        owner: &SampledSession,
        turn_index: usize,
        num_turns: usize,
        jump: bool,
        options: TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        {
            let mut walker = self.walker()?;
            let session = &mut *walker;
            if jump {
                session.seek_to(turn_index)?;
            } else {
                session.advance_to(turn_index)?;
            }
        }
        let request_id = self
            .identity
            .request(&owner.conversation_id, turn_index, options)?;
        self.format_current(owner, turn_index, num_turns, request_id, options)
    }

    fn format_current(
        &self,
        owner: &SampledSession,
        turn_index: usize,
        num_turns: usize,
        request_id: uuid::Uuid,
        options: TurnBuildOptions,
    ) -> anyhow::Result<TurnToSend> {
        let cache_bust = self.resolved_cache_bust(options.cache_bust);
        let media_digest = self.resolved_media_digest(cache_bust.as_ref());
        let mut walker = self.walker()?;
        let session = &mut *walker;
        session.bind_cache_bust(cache_bust.clone());
        session.bind_cache_bust_media_digest(media_digest);
        anyhow::ensure!(
            session.current_turn() == Some(turn_index),
            "retained turn does not match the current materialization frontier"
        );
        let endpoint_name = session.endpoint_override()?.map(str::to_string);
        let (materialized, turn_endpoint) = match &self.endpoint {
            NativeSessionEndpoint::Prepared {
                primary_model_name,
                endpoint_resolver,
            } => {
                let selected = endpoint_resolver.resolve(endpoint_name.as_deref())?;
                let materialized = self.materializer.materialize_prepared(
                    session,
                    selected.endpoint,
                    primary_model_name,
                    options.phase,
                    &aiperf_core::model::exchange::endpoint::Overrides::new(),
                    options.output_token_limit,
                )?;
                (materialized, TurnEndpoint::Prepared(selected.reference))
            }
        };
        let timing = self.turn_metadata(turn_index)?;
        // The request carries only the input length its dataset authored at
        // build time. Nothing is counted, tokenized, or serialized here: the
        // client ISL of the sent body is derived after the response.
        let input_tokens = authored_input_tokens(&timing, &materialized)?;
        // Zero is only a scheduling/sizing hint. The separate optional count
        // remains the authority for measurement admission.
        let input_length = input_tokens
            .map(usize::try_from)
            .transpose()
            .map_err(|_| anyhow::anyhow!("materialized input token count exceeds usize"))?
            .unwrap_or_default();
        let max_output_tokens_authored = materialized.max_tokens.is_some();
        let max_output_tokens = materialized
            .max_tokens
            .map(|tokens| tokens as usize)
            .unwrap_or(self.default_output_tokens);
        let request_correlation_id = materialized
            .accuracy
            .as_ref()
            .map(|accuracy| accuracy.correlation_id.as_str().to_string())
            .unwrap_or_else(|| owner.x_correlation_id.clone());
        let endpoint_path = materialized.endpoint_path;
        let (cache_bust_marker, cache_bust_target) =
            Self::cache_bust_export_fields(cache_bust.as_ref(), options.phase);
        Ok(TurnToSend {
            cache_bust,
            is_spawn: false,
            credit_phase: options.phase,
            uuid: request_id,
            effective_model: Some(materialized.model),
            conversation_id: owner.conversation_id.clone(),
            x_correlation_id: owner.x_correlation_id.clone(),
            request_correlation_id,
            turn_index,
            num_turns,
            input_length,
            input_tokens,
            max_output_tokens,
            max_output_tokens_authored,
            messages: Vec::new(),
            request_body: Some(materialized.body),
            request_headers: materialized.headers,
            request_parameters: materialized.parameters,
            endpoint_path,
            endpoint: turn_endpoint,
            streaming: materialized.streaming,
            audio_duration_seconds: materialized.audio_duration_seconds,
            image_count: materialized.image_count,
            num_choices: materialized.num_choices,
            timestamp_ms: timing.timestamp_ms,
            delay_ms: timing.delay_ms,
            trace_hash_ids: timing
                .trace_hash_ids
                .map(|program| {
                    StoredTraceHashIds::new(
                        program,
                        self.view.programs().clone(),
                        self.segments.clone(),
                    )
                })
                .transpose()?,
            raw_token_ids: materialized
                .raw_token_ids
                .map(|handle| StoredRawTokenIds::new(handle, self.segments.clone())),
            data_policy: TurnDataPolicy::ordinary(),
            response_capture: ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            deferred_body: false,
            session: owner.clone(),
            generate: materialized.generate,
            source_kind: timing.source_kind.clone(),
            replay_source: timing.replay_source.clone(),
            // Built with the root DAG defaults; the agentic replay workload
            // stamps real lineage onto sampled sessions after this build;
            // see `build_deferred_turn`.
            agent_depth: 0,
            parent_correlation_id: None,
            root_correlation_id: None,
            accounting: TurnAccounting::Session,
            cache_bust_marker,
            cache_bust_target,
            outside_slice: false,
            slice_lane: None,
            output_token_limit_override: options.output_token_limit,
            current_turn_boundary: materialized.current_turn_boundary,
        })
    }

    fn materialize_grpc(
        &self,
        owner: &SampledSession,
        turn_index: usize,
        num_turns: usize,
        request_id: uuid::Uuid,
        capture: aiperf_core::endpoints::RawCapturePolicy,
        options: TurnBuildOptions,
    ) -> anyhow::Result<(TurnToSend, aiperf_core::endpoints::PreparedGrpcOperation)> {
        let phase = options.phase;
        let cache_bust = self.resolved_cache_bust(options.cache_bust);
        let media_digest = self.resolved_media_digest(cache_bust.as_ref());
        let mut walker = self.walker()?;
        let session = &mut *walker;
        session.bind_cache_bust(cache_bust.clone());
        session.bind_cache_bust_media_digest(media_digest);
        // A cache miss can reconstruct authored history, but never lost live
        // replies: seek_to owns that context-mode guard. Retained walkers still
        // advance strictly, preserving their replies and rejecting reordered credits.
        if session.current_turn().is_none() && turn_index != 0 {
            session.seek_to(turn_index)?;
        } else {
            session.advance_to(turn_index)?;
        }
        let endpoint_name = session.endpoint_override()?.map(str::to_string);
        let NativeSessionEndpoint::Prepared {
            primary_model_name,
            endpoint_resolver,
        } = &self.endpoint;
        let selected = endpoint_resolver.resolve(endpoint_name.as_deref())?;
        anyhow::ensure!(
            num_turns <= 1 || selected.endpoint.captures_assistant_turn(),
            "worker-local gRPC continuation requires endpoint-owned assistant capture"
        );
        let prepared = session.materialize_prepared_grpc(
            selected.endpoint,
            primary_model_name,
            phase,
            &aiperf_core::model::exchange::endpoint::Overrides::new(),
            request_id,
            capture,
        )?;
        let crate::dataset::request::MaterializedGrpcRequest {
            request: materialized,
            operation,
        } = prepared;
        let timing = self.turn_metadata(turn_index)?;
        let input_tokens = authored_input_tokens(&timing, &materialized)?;
        // Zero is only a scheduling/sizing hint. The separate optional count
        // remains the authority for measurement admission.
        let input_length = input_tokens
            .map(usize::try_from)
            .transpose()
            .map_err(|_| anyhow::anyhow!("materialized input token count exceeds usize"))?
            .unwrap_or_default();
        let max_output_tokens_authored = materialized.max_tokens.is_some();
        let max_output_tokens = materialized
            .max_tokens
            .map(|tokens| tokens as usize)
            .unwrap_or(self.default_output_tokens);
        let request_correlation_id = materialized
            .accuracy
            .as_ref()
            .map(|accuracy| accuracy.correlation_id.as_str().to_string())
            .unwrap_or_else(|| owner.x_correlation_id.clone());
        let (cache_bust_marker, cache_bust_target) =
            Self::cache_bust_export_fields(cache_bust.as_ref(), phase);
        let turn = TurnToSend {
            cache_bust,
            is_spawn: false,
            credit_phase: phase,
            uuid: request_id,
            effective_model: Some(materialized.model),
            conversation_id: owner.conversation_id.clone(),
            x_correlation_id: owner.x_correlation_id.clone(),
            request_correlation_id,
            turn_index,
            num_turns,
            input_length,
            input_tokens,
            max_output_tokens,
            max_output_tokens_authored,
            messages: Vec::new(),
            request_body: None,
            request_headers: materialized.headers,
            request_parameters: materialized.parameters,
            endpoint_path: materialized.endpoint_path,
            endpoint: TurnEndpoint::Prepared(selected.reference),
            streaming: materialized.streaming,
            audio_duration_seconds: materialized.audio_duration_seconds,
            image_count: materialized.image_count,
            num_choices: materialized.num_choices,
            timestamp_ms: timing.timestamp_ms,
            delay_ms: timing.delay_ms,
            trace_hash_ids: timing
                .trace_hash_ids
                .map(|program| {
                    StoredTraceHashIds::new(
                        program,
                        self.view.programs().clone(),
                        self.segments.clone(),
                    )
                })
                .transpose()?,
            raw_token_ids: materialized
                .raw_token_ids
                .map(|handle| StoredRawTokenIds::new(handle, self.segments.clone())),
            data_policy: TurnDataPolicy::ordinary(),
            response_capture: ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            deferred_body: false,
            session: owner.clone(),
            generate: materialized.generate,
            source_kind: timing.source_kind.clone(),
            replay_source: timing.replay_source.clone(),
            // Built with the root DAG defaults; the agentic replay workload
            // stamps real lineage onto sampled sessions after this build;
            // see `build_deferred_turn`.
            agent_depth: 0,
            parent_correlation_id: None,
            root_correlation_id: None,
            accounting: TurnAccounting::Session,
            cache_bust_marker,
            cache_bust_target,
            outside_slice: false,
            slice_lane: None,
            output_token_limit_override: None,
            current_turn_boundary: None,
        };
        Ok((turn, operation))
    }
}

/// Smallest accepted session cache cap.
const MIN_SESSIONS_BOUND: u32 = 1;
/// Largest accepted session cache cap; the oracle's `le=10000000`.
const MAX_SESSIONS_BOUND: u32 = 10_000_000;

/// Environment variable naming the per-owner multi-turn session cache cap.
///
/// @env type: usize
/// @env default: const
/// @env description: Soft retention target for each worker materializer session cache (HTTP and gRPC separately; the issuer-side source is not capped). Default 100000, accepted range 1..=10000000, matching Python AIPerf Environment.WORKER.SESSION_CACHE_MAX_ENTRIES. Self-contained authored histories are evicted least-recently-used and reconstructed on later credits. Live capture-dependent sessions are not evicted: losing their replies would change or refuse a healthy continuation. They remain resident until final-turn completion, explicit close/discard, or same-ID turn-0 replacement. The first eviction and first pinned overflow in each cache log labelled degraded conditions. This is not a hard memory bound or full Python AIPerf eviction parity: live histories can exceed the target and consume additional memory. An unset value uses the default. The override is resolved and cached at worker construction. Invalid values are rejected naming this variable when a worker first retains a multi-turn session; a worker retaining none does not surface the cached error.
const SESSION_CACHE_MAX_ENTRIES_ENV: &str = "AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES";
/// Default per-worker retention target for each multi-turn session cache.
///
/// The value and accepted range mirror the oracle. Self-contained histories
/// remain LRU-evictable; unreconstructable live histories stay resident beyond
/// this soft target until explicit lifecycle cleanup, with a labelled warning.
pub const DEFAULT_MAX_SESSIONS: usize = 100_000;

/// A rejected [`SESSION_CACHE_MAX_ENTRIES_ENV`] override.
///
/// The cap is resolved once per process, so this carries the offending
/// variable's name and detail as owned data; the resolution is cached and
/// reported identically on every later cache operation.
#[derive(Debug, Clone)]
struct SessionCacheCapError {
    var: &'static str,
    message: String,
}

impl std::fmt::Display for SessionCacheCapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} rejected: {}", self.var, self.message)
    }
}

impl std::error::Error for SessionCacheCapError {}

/// Resolve [`SESSION_CACHE_MAX_ENTRIES_ENV`] once per process.
///
/// An unset variable selects [`DEFAULT_MAX_SESSIONS`]. A set value must be an
/// integer inside the oracle's `1..=10_000_000` range: it is a control-input
/// override, so an unusable value fails closed with the variable named rather
/// than silently running with a cap the operator did not ask for.
fn session_cache_max_entries() -> Result<usize, SessionCacheCapError> {
    static CAP: std::sync::OnceLock<Result<usize, (&'static str, String)>> =
        std::sync::OnceLock::new();
    CAP.get_or_init(|| {
        aiperf_core::env::read_raw(SESSION_CACHE_MAX_ENTRIES_ENV)
            .and_then(|raw| {
                aiperf_core::env::parse_bounded_u32(
                    raw.as_deref(),
                    SESSION_CACHE_MAX_ENTRIES_ENV,
                    DEFAULT_MAX_SESSIONS as u32,
                    MIN_SESSIONS_BOUND,
                    MAX_SESSIONS_BOUND,
                )
            })
            .map(|entries| entries as usize)
            .map_err(|error| (error.var(), error.message().to_owned()))
    })
    .clone()
    .map_err(|(var, message)| SessionCacheCapError { var, message })
}

/// One retained value and its position in the eviction-eligible recency index.
struct SessionCacheEntry<V> {
    value: V,
    /// `None` hard-pins this entry until removal or replacement.
    eviction_sequence: Option<u64>,
}

/// An LRU cache with a soft capacity when all remaining entries are hard-pinned.
///
/// Eligible inserts and reuse refresh recency. Overflow evicts oldest unpinned
/// entries first. Worker caches pin capture-dependent sessions because authored history
/// cannot replace their live replies; only explicit lifecycle cleanup releases
/// those entries. Self-contained histories remain evictable and reconstructable.
/// Unlike the oracle, this does not discard live history to enforce a hard cap;
/// pinned overflow is labelled and can consume memory beyond the configured target.
/// Pin classification is evaluated once at insertion and held until replacement,
/// even if a mutable lookup changes the value. Production history requirements
/// are immutable; callers changing pin policy must replace the entry explicitly.
struct SessionCache<V> {
    /// Cache label used in the degraded-condition log fields.
    label: &'static str,
    capacity: Result<usize, SessionCacheCapError>,
    entries: std::collections::HashMap<String, SessionCacheEntry<V>>,
    /// Only eviction-eligible entries, oldest first. Hard pins never enter this
    /// index, so overflow does not scan the potentially over-cap pinned set.
    evictable_recency: std::collections::BTreeMap<u64, String>,
    next_sequence: u64,
    /// Classify a value's immutable pin policy on insertion or replacement.
    pin_at_insert: Option<fn(&str, &V) -> bool>,
    evicted: u64,
    cap_warning_shown: bool,
    pinned_overflow_warning_shown: bool,
}

impl<V> SessionCache<V> {
    /// A cache with the retention target from [`session_cache_max_entries`].
    fn new(label: &'static str, pin_at_insert: Option<fn(&str, &V) -> bool>) -> Self {
        Self::with_capacity(session_cache_max_entries(), label, pin_at_insert)
    }

    fn with_capacity(
        capacity: Result<usize, SessionCacheCapError>,
        label: &'static str,
        pin_at_insert: Option<fn(&str, &V) -> bool>,
    ) -> Self {
        Self {
            label,
            capacity,
            entries: std::collections::HashMap::new(),
            evictable_recency: std::collections::BTreeMap::new(),
            next_sequence: 0,
            pin_at_insert,
            evicted: 0,
            cap_warning_shown: false,
            pinned_overflow_warning_shown: false,
        }
    }

    /// A cache with an explicit cap, for tests that must not race the
    /// process-wide environment resolution.
    #[cfg(test)]
    fn with_test_capacity(capacity: usize, label: &'static str) -> Self {
        Self::with_capacity(Ok(capacity), label, None)
    }

    /// Retained sessions, including any over-cap hard-pinned ones.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(test)]
    fn keys(&self) -> impl Iterator<Item = &String> {
        self.entries.keys()
    }

    #[cfg(test)]
    fn contains_key(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    /// Sessions this cache has evicted under cap pressure.
    #[cfg(test)]
    fn evicted(&self) -> u64 {
        self.evicted
    }

    /// The cache's resolved cap, or the rejected override.
    fn capacity(&self) -> Result<usize, SessionCacheCapError> {
        self.capacity.clone()
    }

    /// Most-recently-used lookup: a reused session becomes the newest entry.
    #[cfg(test)]
    fn get_cloned(&mut self, key: &str) -> Option<V>
    where
        V: Clone,
    {
        let value = self.entries.get(key)?.value.clone();
        self.touch(key);
        Some(value)
    }

    /// Most-recently-used mutable lookup, for the reuse path.
    fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        self.touch(key);
        self.entries.get_mut(key).map(|entry| &mut entry.value)
    }

    /// Look up without changing recency, for late-callback generation checks.
    fn peek(&self, key: &str) -> Option<&V> {
        self.entries.get(key).map(|entry| &entry.value)
    }

    /// Insert or replace `key`, classify its pin policy, and trim eligible LRU entries.
    fn insert(&mut self, key: String, value: V) -> Result<(), SessionCacheCapError> {
        let capacity = self.capacity()?;
        let is_pinned = self
            .pin_at_insert
            .is_some_and(|classify| classify(&key, &value));
        self.remove(&key);
        let eviction_sequence = if is_pinned {
            None
        } else {
            let sequence = self.take_sequence();
            self.evictable_recency.insert(sequence, key.clone());
            Some(sequence)
        };
        self.entries.insert(
            key,
            SessionCacheEntry {
                value,
                eviction_sequence,
            },
        );
        if self.entries.len() > capacity {
            self.evict_overflow(capacity);
        }
        Ok(())
    }

    /// Drop one entry, if present.
    fn remove(&mut self, key: &str) -> Option<V> {
        let entry = self.entries.remove(key)?;
        if let Some(sequence) = entry.eviction_sequence {
            self.evictable_recency.remove(&sequence);
        }
        Some(entry.value)
    }

    /// Next recency stamp. Saturating rather than wrapping: a wrap would
    /// reorder existing entries, and 2^64 touches in one run is unreachable.
    fn take_sequence(&mut self) -> u64 {
        let sequence = self.next_sequence;
        self.next_sequence = self.next_sequence.saturating_add(1);
        sequence
    }

    /// Refresh an eviction-eligible entry without indexing or reclassifying pins.
    fn touch(&mut self, key: &str) {
        let Some(sequence) = self
            .entries
            .get(key)
            .and_then(|entry| entry.eviction_sequence)
        else {
            return;
        };
        let sequence_next = self.take_sequence();
        self.evictable_recency.remove(&sequence);
        self.evictable_recency.insert(sequence_next, key.to_owned());
        if let Some(entry) = self.entries.get_mut(key) {
            entry.eviction_sequence = Some(sequence_next);
        }
    }

    /// Trim unpinned entries least-recently-used first; label any pinned overflow.
    fn evict_overflow(&mut self, capacity: usize) {
        while self.entries.len() > capacity {
            let Some((_, key)) = self.evictable_recency.pop_first() else {
                break;
            };
            if self.entries.remove(&key).is_some() {
                self.evicted = self.evicted.saturating_add(1);
            }
        }
        if self.evicted > 0 && !self.cap_warning_shown {
            self.cap_warning_shown = true;
            tracing::warn!(
                cache = self.label,
                max_entries = capacity,
                condition = "multiturn_session_cache_cap_exceeded",
                degraded = true,
                "multi-turn session cache exceeded its {capacity}-entry retention target; \
                 evicted least-recently-used unpinned sessions; self-contained authored \
                 histories will be reconstructed on later credits"
            );
        }
        if self.entries.len() > capacity && !self.pinned_overflow_warning_shown {
            self.pinned_overflow_warning_shown = true;
            tracing::warn!(
                cache = self.label,
                max_entries = capacity,
                entries = self.entries.len(),
                evicted = self.evicted,
                condition = "multiturn_session_cache_pinned_overflow",
                degraded = true,
                "multi-turn session cache is over its {capacity}-entry retention target; \
                 keeping unreconstructable live history or other hard-pinned context \
                 resident; the cap is soft and memory may exceed the configured target"
            );
        }
    }
}

/// How a source draws its next conversation.
#[derive(Clone, Copy)]
enum DrawMode {
    /// Step a stateful sampler over this shard's owned corpus. The shard
    /// recycles inside its own residue class.
    Owned,
    /// Address absolute positions of the whole sampleable corpus, for an
    /// external issuer that names every position per credit (controller-owned
    /// routing). `next`/`stride` drive the local cursor [`ConversationSource::next`]
    /// falls back to; the issuer's positions replace it.
    Position { next: u64, stride: u64 },
}

/// The one sampler a whole run draws from, built on the first phase that needs
/// it and reused by every later phase.
///
/// Python builds its dataset sampler once per run and shares it across every
/// phase, so a `random`/`shuffle` cursor keeps advancing phase to phase. Each
/// Rust phase builds its own [`NativeDatasetConversationSource`], so without
/// this the second phase would construct a fresh sampler on its own per-phase
/// derived seed, rewinding the run's draw cursor to zero and re-entering the
/// corpus at an unrelated point instead of continuing through it.
///
/// The `DrawMode` is cached with the sampler because the two pin each other:
/// the variant selects which corpus the sampler spans, and re-deriving one
/// without the other could pair a position-addressed draw with an
/// owned-corpus sampler. Only the variant is authoritative across phases: a
/// cached `Position`'s `next`/`stride` are its phase-zero origin and are never
/// re-read — every phase's source recomputes them from the run-global phase
/// draw base and this shard's partition so the cursor CONTINUES the global
/// frontier instead of restarting at this shard's first owned position.
#[derive(Clone, Default)]
pub struct RunScopedSampler(
    std::rc::Rc<std::cell::RefCell<Option<(crate::dataset::SharedSampler, DrawMode)>>>,
    std::rc::Rc<std::cell::RefCell<Option<cache_bust::RunScopedMarkers>>>,
    std::rc::Rc<std::cell::RefCell<aiperf_core::dispatch::identity::IdentityMint>>,
    std::rc::Rc<std::cell::Cell<u64>>,
);

impl RunScopedSampler {
    /// Shared identity custody for all sources composed by this run.
    pub fn identity_mint(
        &self,
    ) -> std::rc::Rc<std::cell::RefCell<aiperf_core::dispatch::identity::IdentityMint>> {
        self.2.clone()
    }

    /// An empty slot for one run.
    pub fn new() -> Self {
        Self::default()
    }

    /// Share marker identity across phase sources, including sequential sources
    /// that do not reuse the sampler cursor. Run identity and lane cannot change.
    pub fn cache_bust_markers(
        &self,
        benchmark_id: &str,
        target: aiperf_core::model::exchange::cache_bust::CacheBustTarget,
        partition: Option<ModuloWorkerGroupPartition>,
    ) -> anyhow::Result<cache_bust::RunScopedMarkers> {
        let mut slot = self.1.borrow_mut();
        let markers = slot.get_or_insert_with(|| {
            cache_bust::RunScopedMarkers::new(benchmark_id.to_owned(), target, partition)
        });
        anyhow::ensure!(
            markers.matches_config(benchmark_id, target, partition),
            "scheduled cache-bust run identity, target or source lane changed across phases"
        );
        Ok(markers.clone())
    }

    /// The sampler an earlier phase of this run already built, if any.
    fn get(&self) -> Option<(crate::dataset::SharedSampler, DrawMode)> {
        self.0.borrow().clone()
    }

    /// Publish the run's sampler and return a handle to it for this phase.
    fn store(
        &self,
        sampler: crate::dataset::SharedSampler,
        draw: DrawMode,
    ) -> crate::dataset::SharedSampler {
        *self.0.borrow_mut() = Some((sampler.clone(), draw));
        sampler
    }
}

/// Native handle-only dataset source used by online scheduled workloads.
pub struct NativeDatasetConversationSource {
    identity_basis: IdentityBasis,
    identity_seed: u64,
    identity_lane: u64,
    identity_scope: String,
    identity_request_phases: std::rc::Rc<[String; 2]>,
    /// Source-local latch: run-shared generations may advance in other phases.
    identity_started: std::cell::Cell<bool>,
    identity_mint: std::rc::Rc<std::cell::RefCell<aiperf_core::dispatch::identity::IdentityMint>>,
    identity_generation: std::rc::Rc<std::cell::Cell<u64>>,
    /// Generation and rebuild occurrence allocated when each correlation label opened.
    /// Deferred reconstruction and metadata lookups reuse both instead of
    /// allocating, so continuation identity is independent of reply order.
    /// Removed only on runtime retirement, never by eager walker release.
    identity_sessions: std::cell::RefCell<std::collections::HashMap<String, (u64, u64)>>,
    /// Number of times an externally dispatched correlation was rebuilt after
    /// retirement. This is not reset with the session, so truncation can mint a
    /// fresh request UUID without confusing it with a predecessor incarnation.
    identity_rebuilds: std::cell::RefCell<std::collections::HashMap<String, u64>>,
    markers: Option<cache_bust::RunScopedMarkers>,
    /// Whether resolved request projections suffix media UUIDs with the RID digest.
    cache_bust_media_uuids: bool,
    /// Resident data visible to every sampled position.
    view: crate::dataset::ResidentDatasetView,
    /// Root-only selection used by scheduled enumeration (including fixed schedule).
    enumeration_view: crate::dataset::ResidentDatasetView,
    /// All loaded resident conversations owned by this worker group for inputs.json.
    /// Unlike the dispatch selection, this includes DAG descendants.
    artifact_view: crate::dataset::ResidentDatasetView,
    sampler: Box<dyn crate::dataset::Sampler>,
    /// The VARIANT is selected once at construction and pins which corpus
    /// `sampler` spans, so the two are never re-selected independently. The
    /// `Position` counter inside it does advance: `next` writes the field back
    /// on every position draw.
    draw: DrawMode,
    endpoint: NativeSessionEndpoint,
    materializer: std::sync::Arc<dyn crate::dataset::RequestMaterializer>,
    response_tokenizer: std::sync::Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    default_output_tokens: usize,
    /// Scheduled gRPC keeps request materialization and response capture on
    /// one worker-local session owner.
    defer_turn_bodies: bool,
    /// Run-owned timing projection; resident authored metadata stays unchanged.
    ignore_trace_delays: bool,
    /// End a multi-turn conversation when one of its turns is truncated at the
    /// output-token cap (`--end-conversation-on-truncation`).
    end_conversation_on_truncation: bool,
    /// Live sessions keyed by x_correlation_id. A session is created on its
    /// conversation's first turn and retained so multi-turn continuations
    /// reuse the same walking state and captured replies. Single-turn
    /// conversations don't keep a session after their only turn is built, and
    /// a multi-turn entry is released once its last authored turn is built
    /// (see [`Self::release_session`]): retention lasts exactly as long as a
    /// continuation still exists. Deliberately not bounded by
    /// [`SESSION_CACHE_MAX_ENTRIES_ENV`]: the oracle's cap is per worker, but
    /// this one source holds every live multi-turn session of a centralized
    /// run, so a per-worker cap would evict healthy conversations. Conversation
    /// completion and explicit retirement release entries; a non-final failed
    /// turn may retain its session and continue with captured content.
    sessions: std::cell::RefCell<std::collections::HashMap<String, SampledSession>>,
}

impl NativeDatasetConversationSource {
    /// Honor loader sampling with injected sampler and prepared endpoint
    /// resolution registries.
    #[allow(clippy::too_many_arguments)]
    pub fn preferred_with_prepared_resolver(
        view: crate::dataset::ResidentDatasetView,
        model: impl Into<String>,
        default_output_tokens: usize,
        rng_root: aiperf_core::rng::RngRoot,
        samplers: &crate::dataset::SamplerRegistry,
        endpoint_resolver: std::rc::Rc<dyn PreparedTurnEndpointResolver>,
    ) -> anyhow::Result<Self> {
        Self::preferred_with_prepared_resolver_for_partition(
            view,
            model,
            default_output_tokens,
            rng_root,
            samplers,
            endpoint_resolver,
            None,
            None,
        )
    }

    /// Inject a per-thread worker group partition. `None` reads
    /// `AIPERF_WORKER_GROUP_ID`/`AIPERF_WORKER_GROUP_COUNT` from the process environment.
    #[allow(clippy::too_many_arguments)]
    pub fn preferred_with_prepared_resolver_for_partition(
        view: crate::dataset::ResidentDatasetView,
        model: impl Into<String>,
        default_output_tokens: usize,
        rng_root: aiperf_core::rng::RngRoot,
        samplers: &crate::dataset::SamplerRegistry,
        endpoint_resolver: std::rc::Rc<dyn PreparedTurnEndpointResolver>,
        worker_group_partition: Option<aiperf_core::model::distributed::ModuloWorkerGroupPartition>,
        run_sampler: Option<&RunScopedSampler>,
    ) -> anyhow::Result<Self> {
        let strategy = view.sampling_strategy().to_owned();
        let mut source = Self::new_with_endpoint(
            view,
            |selected| Ok(samplers.create(&strategy, selected, rng_root)?),
            run_sampler,
            NativeSessionEndpoint::Prepared {
                primary_model_name: model.into(),
                endpoint_resolver,
            },
            std::sync::Arc::new(crate::dataset::EndpointRequestMaterializer),
            std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            default_output_tokens,
            worker_group_partition,
            false,
        )?;
        source.identity_seed = rng_root.seed().unwrap_or(0);
        Ok(source)
    }

    /// Construct a source an **external issuer** addresses by absolute corpus
    /// position, over the whole corpus.
    ///
    /// This is the controller-owned-routing shape
    /// (`crate::scheduling::credit_work`): the controller owns the run's one
    /// sampler — replaying the dataset's own strategy and seed — and names the
    /// drawn sampleable-corpus index per credit, so this process must neither
    /// own a residue class of the corpus nor apply a sampler policy of its own.
    /// Index `k` resolves to the `k`th sampleable conversation in corpus order,
    /// whatever strategy the dataset authored: applying the strategy here too
    /// would sample the controller's draw a second time. There is deliberately
    /// no residue-class ownership at all.
    pub fn whole_corpus_position_addressed_with_prepared_resolver(
        view: crate::dataset::ResidentDatasetView,
        model: impl Into<String>,
        default_output_tokens: usize,
        endpoint_resolver: std::rc::Rc<dyn PreparedTurnEndpointResolver>,
        run_sampler: Option<&RunScopedSampler>,
    ) -> anyhow::Result<Self> {
        Self::new_with_endpoint(
            view,
            |selected| {
                Ok(Box::new(crate::dataset::SequentialSampler::new(
                    selected.selected_positions().collect(),
                )?))
            },
            run_sampler,
            NativeSessionEndpoint::Prepared {
                primary_model_name: model.into(),
                endpoint_resolver,
            },
            std::sync::Arc::new(crate::dataset::EndpointRequestMaterializer),
            std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            default_output_tokens,
            None,
            true,
        )
    }

    /// Construct a sequential source through one directly prepared endpoint.
    #[cfg(any(test, feature = "test-util"))]
    pub fn sequential_with_prepared_endpoint(
        view: crate::dataset::ResidentDatasetView,
        model: impl Into<String>,
        default_output_tokens: usize,
        table: std::rc::Rc<aiperf_core::endpoints::PreparedEndpointTable>,
        endpoint: aiperf_core::model::exchange::credit::PreparedEndpointReference,
    ) -> anyhow::Result<Self> {
        let endpoint_resolver: std::rc::Rc<dyn PreparedTurnEndpointResolver> =
            std::rc::Rc::new(PreparedEndpointTableResolver::single(table, endpoint)?);
        Self::sequential_with_prepared_resolver(
            view,
            model,
            default_output_tokens,
            endpoint_resolver,
        )
    }

    /// Construct a sequential source with a prepared resolver built once by
    /// the owning harness.
    pub fn sequential_with_prepared_resolver(
        view: crate::dataset::ResidentDatasetView,
        model: impl Into<String>,
        default_output_tokens: usize,
        endpoint_resolver: std::rc::Rc<dyn PreparedTurnEndpointResolver>,
    ) -> anyhow::Result<Self> {
        Self::sequential_with_prepared_resolver_for_partition(
            view,
            model,
            default_output_tokens,
            endpoint_resolver,
            None,
        )
    }

    /// Inject a per-thread worker group partition. `None` reads
    /// `AIPERF_WORKER_GROUP_ID`/`AIPERF_WORKER_GROUP_COUNT` from the process environment.
    pub fn sequential_with_prepared_resolver_for_partition(
        view: crate::dataset::ResidentDatasetView,
        model: impl Into<String>,
        default_output_tokens: usize,
        endpoint_resolver: std::rc::Rc<dyn PreparedTurnEndpointResolver>,
        worker_group_partition: Option<aiperf_core::model::distributed::ModuloWorkerGroupPartition>,
    ) -> anyhow::Result<Self> {
        Self::new_with_endpoint(
            view,
            |selected| {
                Ok(Box::new(crate::dataset::SequentialSampler::new(
                    selected.selected_positions().collect(),
                )?))
            },
            None,
            NativeSessionEndpoint::Prepared {
                primary_model_name: model.into(),
                endpoint_resolver,
            },
            std::sync::Arc::new(crate::dataset::EndpointRequestMaterializer),
            std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            default_output_tokens,
            worker_group_partition,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_endpoint(
        view: crate::dataset::ResidentDatasetView,
        make_sampler: impl Fn(
            &crate::dataset::ResidentDatasetView,
        ) -> anyhow::Result<Box<dyn crate::dataset::Sampler>>,
        run_sampler: Option<&RunScopedSampler>,
        endpoint: NativeSessionEndpoint,
        materializer: std::sync::Arc<dyn crate::dataset::RequestMaterializer>,
        response_tokenizer: std::sync::Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
        default_output_tokens: usize,
        worker_group_partition: Option<aiperf_core::model::distributed::ModuloWorkerGroupPartition>,
        whole_corpus_positions: bool,
    ) -> anyhow::Result<Self> {
        if default_output_tokens == 0 {
            anyhow::bail!("native dataset default output tokens must be positive");
        }

        let artifact_partition = worker_group_partition
            .or_else(ModuloWorkerGroupPartition::from_env)
            .filter(|partition| partition.worker_group_count() > 1);
        // Artifact ownership follows every loaded resident position, not the
        // root-only sampling index. The controller's round-robin merge inverts
        // this exact partition, even when a root has DAG descendants.
        let artifact_view = match artifact_partition {
            Some(partition) => {
                let positions: std::sync::Arc<[usize]> = view
                    .selected_positions()
                    .enumerate()
                    .filter_map(|(index, position)| {
                        partition.owns(index as u64).then_some(position)
                    })
                    .collect::<Vec<_>>()
                    .into();
                view.derive(positions)
                    .map_err(|error| anyhow::anyhow!(error))?
            }
            None => view.clone(),
        };
        let sampleable_positions = view.sampleable_positions().collect::<Vec<_>>().into();
        let sampleable_view = view
            .derive(sampleable_positions)
            .map_err(|error| anyhow::anyhow!(error))?;
        let ownership = match worker_group_partition {
            // Controller-owned routing owns no residue class at all: an external
            // issuer names absolute corpus positions, so an ownership filter here
            // (including one this worker-group process would otherwise inherit
            // from `AIPERF_WORKER_GROUP_*`) would hide positions it can
            // legitimately name.
            _ if whole_corpus_positions => None,
            Some(partition) if partition.worker_group_count() > 1 => Some(partition),
            None => ModuloWorkerGroupPartition::from_env()
                .filter(|partition| partition.worker_group_count() > 1),
            Some(_) => None,
        };
        let owns = |index: usize| {
            ownership
                .map(|partition| partition.owns(index as u64))
                .unwrap_or(true)
        };
        let owned_positions: std::sync::Arc<[usize]> = sampleable_view
            .selected_positions()
            .enumerate()
            .filter_map(|(index, position)| owns(index).then_some(position))
            .collect::<Vec<_>>()
            .into();
        if ownership.is_some() && owned_positions.is_empty() {
            anyhow::bail!(
                "conversation partition owns no sampleable sessions; reduce workers/worker groups \
                 so every shard receives at least one conversation"
            );
        }
        let owned_view = sampleable_view
            .derive(owned_positions)
            .map_err(|error| anyhow::anyhow!(error))?;
        let cached = run_sampler.and_then(RunScopedSampler::get);
        let (sampler, draw): (Box<dyn crate::dataset::Sampler>, DrawMode) = match cached {
            // Only the variant is cached: it pins which corpus the shared
            // sampler spans, and the selection inputs are run-fixed.
            Some((shared, cached_draw)) => (Box::new(shared), cached_draw),
            None => {
                let (sampler, draw) = if whole_corpus_positions {
                    // Stride 1 from offset 0: every position, addressed by the
                    // caller. Fails closed rather than degrading to a local
                    // cursor, because a caller in this mode has no cursor of its
                    // own to fall back to and would silently execute the wrong
                    // conversations.
                    let full = make_sampler(&sampleable_view)?;
                    if full.at_position(0).is_none() {
                        anyhow::bail!(
                            "this dataset's sampler cannot address absolute corpus positions, so \
                             an external issuer cannot name conversations for it"
                        );
                    }
                    (full, DrawMode::Position { next: 0, stride: 1 })
                } else {
                    (make_sampler(&owned_view)?, DrawMode::Owned)
                };
                match run_sampler {
                    Some(slot) => {
                        let shared = slot.store(crate::dataset::SharedSampler::new(sampler), draw);
                        (Box::new(shared), draw)
                    }
                    None => (sampler, draw),
                }
            }
        };
        let resolves_whole_corpus = matches!(draw, DrawMode::Position { .. });
        Ok(Self {
            // Direct constructors explicitly declare a local identity scope.
            // Live/hosted composition must replace it with its RunWide mint.
            identity_basis: IdentityBasis::LocalDeclared,
            identity_seed: 0,
            identity_lane: aiperf_core::dispatch::identity::absolute_lane(
                ownership.map_or(0, |partition| partition.worker_group_id()),
                0,
            ),
            identity_scope: "source".into(),
            identity_request_phases: std::rc::Rc::new([
                "source:Warmup".into(),
                "source:Profiling".into(),
            ]),
            identity_started: std::cell::Cell::new(false),
            identity_mint: run_sampler.map_or_else(Default::default, |run| run.2.clone()),
            identity_generation: run_sampler.map_or_else(Default::default, |run| run.3.clone()),
            identity_sessions: Default::default(),
            identity_rebuilds: Default::default(),
            markers: None,
            cache_bust_media_uuids: false,
            view: if resolves_whole_corpus {
                sampleable_view
            } else {
                owned_view.clone()
            },
            enumeration_view: owned_view,
            artifact_view,
            sampler,
            draw,
            endpoint,
            materializer,
            response_tokenizer,
            default_output_tokens,
            defer_turn_bodies: false,
            ignore_trace_delays: false,
            end_conversation_on_truncation: false,
            sessions: std::cell::RefCell::new(std::collections::HashMap::new()),
        })
    }

    /// Return the source's resident resolution view.
    pub fn resident_view(&self) -> &crate::dataset::ResidentDatasetView {
        &self.view
    }

    /// Replace the tokenizer used when a response omits authoritative usage.
    pub fn with_response_tokenizer(
        mut self,
        tokenizer: std::sync::Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    ) -> Self {
        self.response_tokenizer = tokenizer;
        self
    }

    /// Replace request-body construction with an injected materialization
    /// policy.
    ///
    /// Simulator adapters use this to consume segment-backed trace identities
    /// without formatting bytes that their dispatcher will never read. Online
    /// sources retain `EndpointRequestMaterializer` by default.
    pub fn with_request_materializer(
        mut self,
        materializer: std::sync::Arc<dyn crate::dataset::RequestMaterializer>,
    ) -> Self {
        self.materializer = materializer;
        self
    }

    /// Build scheduled turns as identity-only credits so a gRPC worker is the
    /// sole owner of the endpoint session and its native operation.
    pub fn with_deferred_turn_bodies(mut self, defer: bool) -> Self {
        self.defer_turn_bodies = defer;
        self
    }

    /// Suppress relative inter-turn delays in this source's runtime timing view.
    /// Absolute timestamps and shared resident/cached metadata are preserved.
    pub fn with_ignore_trace_delays(mut self, ignore: bool) -> Self {
        self.ignore_trace_delays = ignore;
        self
    }

    /// End a multi-turn conversation when one of its turns is truncated at the
    /// output-token cap.
    pub fn with_end_conversation_on_truncation(mut self, enabled: bool) -> Self {
        self.end_conversation_on_truncation = enabled;
        self
    }

    /// Attach run-owned mint state to a source that owns new session draws.
    /// Controller-routed worker reconstruction must not attach a local mint.
    pub fn with_cache_bust_markers(mut self, markers: cache_bust::RunScopedMarkers) -> Self {
        self.markers = Some(markers);
        self
    }

    /// Enable or disable media-UUID suffixing on resolved request projections.
    /// This is source policy, not marker text, so worker-local materialization
    /// preserves it without extending the distributed credit wire.
    pub fn with_cache_bust_media_uuids(mut self, enabled: bool) -> Self {
        self.cache_bust_media_uuids = enabled;
        self
    }

    fn session(
        &self,
        conversation_id: &str,
        correlation_id: Option<String>,
    ) -> anyhow::Result<SampledSession> {
        self.session_with_marker(conversation_id, correlation_id, None, None)
    }

    fn session_with_marker(
        &self,
        conversation_id: &str,
        correlation_id: Option<String>,
        cache_bust: Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker>,
        identity_generation: Option<u64>,
    ) -> anyhow::Result<SampledSession> {
        if let Some(session) = correlation_id
            .as_ref()
            .and_then(|id| self.sessions.borrow().get(id).cloned())
        {
            return Ok(session);
        }
        let retained = correlation_id
            .as_ref()
            .and_then(|id| self.identity_sessions.borrow().get(id).copied());
        let (generation, occurrence) = match (retained, identity_generation) {
            (Some((generation, occurrence)), _) => (generation, occurrence),
            (None, Some(generation)) => {
                let occurrence = correlation_id.as_ref().map_or(0, |id| {
                    let mut rebuilds = self.identity_rebuilds.borrow_mut();
                    let occurrence = rebuilds.get(id).copied().unwrap_or(0);
                    rebuilds.insert(id.clone(), occurrence + 1);
                    occurrence
                });
                (generation, occurrence)
            }
            (None, None) => {
                let generation = self.identity_generation.get();
                self.identity_generation.set(
                    generation
                        .checked_add(1)
                        .ok_or_else(|| anyhow::anyhow!("session identity generation overflow"))?,
                );
                (generation, 0)
            }
        };
        self.identity_started.set(true);
        let x_correlation_id = match correlation_id {
            Some(id) => id,
            None => self
                .identity_mint
                .borrow_mut()
                .mint(
                    aiperf_core::dispatch::identity::IdentityKind::Session,
                    aiperf_core::dispatch::identity::IdentityCoordinates {
                        seed: self.identity_seed,
                        phase: &self.identity_scope,
                        template: conversation_id,
                        lane: self.identity_lane,
                        lane_generation: generation,
                        occurrence: 0,
                        session_position: 0,
                        attempt: 0,
                    },
                )?
                .to_string(),
        };
        if retained.is_none() {
            self.identity_sessions
                .borrow_mut()
                .insert(x_correlation_id.clone(), (generation, occurrence));
        }
        let id = crate::dataset::model::SessionId::from(conversation_id);
        let resident_position = self.view.position_for_session(&id).ok_or_else(|| {
            anyhow::anyhow!("native dataset session {conversation_id:?} is not sampleable")
        })?;
        let backend = NativeSessionBackend {
            identity: NativeSessionIdentity {
                seed: self.identity_seed,
                lane: self.identity_lane,
                generation,
                occurrence,
                request_phases: self.identity_request_phases.clone(),
                mint: self.identity_mint.clone(),
            },
            cache_bust,
            cache_bust_media_uuids: self.cache_bust_media_uuids,
            session: std::cell::RefCell::new(None),
            session_values: std::cell::RefCell::new(std::collections::BTreeMap::new()),
            resident_position,
            allows_response_chaining: NativeSessionBackend::resolve_response_chaining(
                &self.view,
                resident_position,
            ),
            view: self.view.clone(),
            session_id: id,
            endpoint: self.endpoint.clone(),
            materializer: self.materializer.clone(),
            response_tokenizer: self.response_tokenizer.clone(),
            segments: self.view.segments().clone(),
            default_output_tokens: self.default_output_tokens,
            defer_turn_bodies: self.defer_turn_bodies,
            ignore_trace_delays: self.ignore_trace_delays,
        };
        let session = SampledSession {
            conversation_id: conversation_id.to_string(),
            x_correlation_id: x_correlation_id.clone(),
            backend: std::rc::Rc::new(backend),
        };
        // Cache the session for continuation turns if this conversation has
        // multiple turns (multi-turn conversation). Single-turn conversations
        // don't keep a session after their only turn is built.
        let num_turns = self
            .view
            .metadata_at(resident_position)
            .ok_or_else(|| {
                anyhow::anyhow!("resident position {resident_position:?} has no metadata")
            })?
            .turns
            .len();
        if num_turns > 1 && !self.defer_turn_bodies {
            self.sessions
                .borrow_mut()
                .insert(x_correlation_id, session.clone());
        }
        Ok(session)
    }

    fn session_at_position(
        &self,
        position: crate::dataset::ResidentPosition,
        correlation_id: Option<String>,
        draw_ordinal: Option<u64>,
        identity_generation: Option<u64>,
    ) -> anyhow::Result<SampledSession> {
        let conversation_id = self
            .view
            .metadata_at(position)
            .ok_or_else(|| anyhow::anyhow!("sampled resident position {position} is unavailable"))?
            .conversation_id
            .as_str();
        let marker = self
            .markers
            .as_ref()
            .map(|markers| markers.mint(conversation_id, correlation_id.as_deref(), draw_ordinal))
            .transpose()?
            .flatten();
        self.session_with_marker(conversation_id, correlation_id, marker, identity_generation)
    }

    /// Generate every loaded conversation's formatted per-turn request bodies
    /// before dispatch, preserving resident insertion order and authored session ids.
    /// Each multi-turn conversation formats its authored turns individually,
    /// as the Python dataset manager does. In live-reply modes those file payloads
    /// intentionally differ from later request bodies with captured replies.
    pub fn build_input_payloads(&self) -> anyhow::Result<Option<Vec<UpFrontInputSession>>> {
        // Each worker group projects its owned resident positions, which the
        // controller re-interleaves (`shard_artifacts::merge_worker_group_inputs_json`).
        // Across groups the union is the complete loaded corpus, including rows
        // outside phase dispatch filters. Preserve resident insertion order.
        let mut sessions = Vec::with_capacity(self.artifact_view.selected_positions().len());
        for position in self.artifact_view.selected_positions() {
            let metadata = self.artifact_view.metadata_at(position).ok_or_else(|| {
                anyhow::anyhow!("resident artifact position {position:?} has no metadata")
            })?;
            let conversation_id = metadata.conversation_id.as_str();
            let num_turns = metadata.turns.len();
            let has_source_program = self
                .artifact_view
                .conversation_at(position)
                .and_then(|conversation| conversation.turns.first())
                .is_some_and(|turn| turn.message_program.is_some());
            let mut walker = crate::dataset::ConversationSession::from_view(
                self.artifact_view.clone(),
                crate::dataset::model::SessionId::from(conversation_id),
            )?;
            let mut payloads = Vec::with_capacity(num_turns);
            for turn_index in 0..num_turns {
                walker.advance_to(turn_index)?;
                let endpoint_name = walker.endpoint_override()?.map(str::to_string);
                let NativeSessionEndpoint::Prepared {
                    primary_model_name,
                    endpoint_resolver,
                } = &self.endpoint;
                let selected = endpoint_resolver.resolve(endpoint_name.as_deref())?;
                let body = if num_turns > 1 || has_source_program {
                    walker.materialize_authored_input_prepared(
                        selected.endpoint,
                        primary_model_name,
                    )?
                } else {
                    // Keep the ordinary single-turn materializer path, whose
                    // request bytes also match the dispatched wire.
                    self.materializer
                        .materialize_prepared(
                            &walker,
                            selected.endpoint,
                            primary_model_name,
                            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                            &aiperf_core::model::exchange::endpoint::Overrides::new(),
                            None,
                        )?
                        .body
                };
                payloads.push(input_artifact_body(&body)?);
            }
            sessions.push(UpFrontInputSession {
                session_id: conversation_id.to_string(),
                payloads,
            });
        }
        Ok(Some(sessions))
    }

    /// Drop a finished conversation's retained walking state.
    ///
    /// A cached session exists only to carry walking state and captured
    /// replies from one turn of its conversation to the next. Once the source
    /// answers that no continuation exists, no further turn of that
    /// conversation can be built, so keeping the entry would pin the
    /// conversation's walker, its captured reply wires, and its view for the
    /// rest of the phase — one entry per completed multi-turn conversation.
    /// Idempotent: deferred and single-turn conversations never cache an
    /// entry, so removing one is a no-op.
    fn release_session(&self, x_correlation_id: &str) {
        self.sessions.borrow_mut().remove(x_correlation_id);
    }

    /// Runtime retirement: drop walker state and the label's coordinate binding.
    fn retire_identity(&self, x_correlation_id: &str) {
        self.release_session(x_correlation_id);
        self.identity_sessions.borrow_mut().remove(x_correlation_id);
    }
}

pub fn input_artifact_body(body: &RequestBody) -> anyhow::Result<bytes::Bytes> {
    match body {
        RequestBody::WebSocket(operation) => Ok(operation.to_artifact_bytes()?),
        body => Ok(body.to_wire()?),
    }
}

impl ConversationSource for NativeDatasetConversationSource {
    fn retire_conversation_identity(&self, correlation_id: &str) {
        self.retire_identity(correlation_id);
    }

    fn configure_identity(
        &mut self,
        seed: u64,
        phase_scope: &str,
        mint: std::rc::Rc<std::cell::RefCell<aiperf_core::dispatch::identity::IdentityMint>>,
    ) -> Result<IdentityBasis, IdentityConfigRequired> {
        if self.identity_started.get() {
            return Err(IdentityConfigRequired {
                source_type: "native dataset source after session identity allocation",
            });
        }
        self.identity_seed = seed;
        self.identity_scope = phase_scope.to_owned();
        self.identity_request_phases = std::rc::Rc::new([
            format!("{phase_scope}:Warmup"),
            format!("{phase_scope}:Profiling"),
        ]);
        self.identity_mint = mint;
        self.identity_basis = IdentityBasis::RunWide;
        Ok(self.identity_basis)
    }

    fn identity_basis(&self) -> Option<IdentityBasis> {
        Some(self.identity_basis)
    }

    fn identity_lane(&self) -> u64 {
        self.identity_lane
    }

    fn identity_phase_scope(&self) -> &str {
        &self.identity_scope
    }

    fn identity_seed(&self) -> u64 {
        self.identity_seed
    }

    fn identity_mint(
        &self,
    ) -> Option<std::rc::Rc<std::cell::RefCell<aiperf_core::dispatch::identity::IdentityMint>>>
    {
        Some(self.identity_mint.clone())
    }

    fn cache_bust_phase(&self) -> Option<cache_bust::RunScopedMarkers> {
        self.markers.clone()
    }

    fn defers_turn_bodies(&self) -> bool {
        self.defer_turn_bodies
    }

    fn end_conversation_on_truncation(&self) -> bool {
        self.end_conversation_on_truncation
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: resident enumeration positions are validated"
    )]
    fn conversations(
        &self,
    ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_> {
        Box::new(self.enumeration_view.selected_positions().map(|position| {
            self.enumeration_view
                .metadata_at(position)
                .expect("resident enumeration positions are validated")
        }))
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: resident resolution positions are validated"
    )]
    fn sampled_conversations(
        &self,
    ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_> {
        Box::new(self.view.selected_positions().map(|position| {
            self.view
                .metadata_at(position)
                .expect("resident resolution positions are validated")
        }))
    }

    fn start_full_pass(&mut self, phase_draw_base: u64) -> anyhow::Result<()> {
        let position = match self.draw {
            DrawMode::Owned => None,
            DrawMode::Position { .. } => Some(phase_draw_base),
        };
        self.sampler
            .start_full_pass(position)
            .map_err(|error| anyhow::anyhow!(error))
    }

    fn materialize_input_payloads(&self) -> anyhow::Result<Option<Vec<UpFrontInputSession>>> {
        self.build_input_payloads()
    }

    fn next(&mut self, x_correlation_id: Option<String>) -> anyhow::Result<SampledSession> {
        let ordinal = match self.draw {
            DrawMode::Owned => None,
            DrawMode::Position { next, .. } => Some(next),
        };
        let id = match self.draw {
            DrawMode::Owned => self.sampler.next(),
            DrawMode::Position { next, stride } => {
                // Saturating, not wrapping or checked: wrapping would silently
                // restart this shard at position 0 and re-issue the corpus from
                // the top, and checked would have to fail a draw that cannot
                // legitimately fail. Freezing on one position is the least
                // damaging of the three, and 2^64 draws is unreachable anyway.
                self.draw = DrawMode::Position {
                    next: next.saturating_add(stride),
                    stride,
                };
                match self.sampler.at_position(next) {
                    Some(id) => id,
                    // The constructor selects `Position` only after probing
                    // `at_position`, so this is unreachable; degrade to the
                    // stateful draw rather than panic on the issue path.
                    None => self.sampler.next(),
                }
            }
        };
        self.session_at_position(id, x_correlation_id, ordinal, None)
    }

    fn is_position_addressed(&self) -> bool {
        matches!(self.draw, DrawMode::Position { .. })
    }

    fn next_at_position(
        &mut self,
        position: u64,
        x_correlation_id: Option<String>,
        identity_generation: u64,
    ) -> anyhow::Result<SampledSession> {
        let id = match self.draw {
            // The `Position` cursor is deliberately NOT advanced: the caller's
            // position sequence replaces it, and advancing both would consume
            // two positions per draw.
            DrawMode::Position { .. } => match self.sampler.at_position(position) {
                Some(id) => id,
                // The constructor selects `Position` only after probing
                // `at_position`, so this is unreachable; degrade to the
                // stateful draw rather than panic on the issue path.
                None => self.sampler.next(),
            },
            DrawMode::Owned => self.sampler.next(),
        };
        let ordinal = self.is_position_addressed().then_some(position);
        self.session_at_position(id, x_correlation_id, ordinal, Some(identity_generation))
    }

    /// Build the continuation after the turn identified by `credit`. Returns
    /// `None` for a final turn. Produced assistant content is captured for any
    /// terminal, while a contentless terminal contributes no empty turn;
    /// either way the session continues. See the sibling `next_turn_by_id`
    /// above for the product contract this preserves.
    fn next_turn_by_id(
        &self,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
        response: PreparedTurnResponse,
        options: TurnBuildOptions,
    ) -> anyhow::Result<Option<TurnToSend>> {
        let options = TurnBuildOptions {
            cache_bust: aiperf_core::dispatch::turn::CacheBustBinding::Resolved(
                credit.cache_bust.as_ref(),
            ),
            ..options
        };
        if !self.defer_turn_bodies {
            if credit.turn_index + 1 >= credit.num_turns {
                self.retire_identity(&credit.x_correlation_id);
                return Ok(None);
            }
            let session =
                self.session_for(&credit.conversation_id, credit.x_correlation_id.clone())?;
            let mut next = session.backend.build_next_turn_at(
                &session,
                credit.turn_index + 1,
                credit.num_turns,
                response,
                options,
            )?;
            // Chain the DAG identity forward from the credit (Python
            // `TurnToSend.from_previous_credit`).
            next.agent_depth = credit.agent_depth;
            next.parent_correlation_id = credit.parent_correlation_id.clone();
            next.root_correlation_id = credit.root_correlation_id.clone();
            next.cache_bust = credit.cache_bust.clone();
            next.accounting = credit.accounting;
            // The cache carries one conversation's state from a turn to its
            // successor. Having built the last authored turn there is no
            // successor, so release the entry instead of pinning this
            // conversation's walker and captured reply wires until the phase
            // ends. The turn keeps its own handle to the same backend.
            if next.turn_index + 1 >= next.num_turns {
                self.release_session(&credit.x_correlation_id);
            }
            return Ok(Some(next));
        }
        if credit.turn_index + 1 >= credit.num_turns {
            self.retire_identity(&credit.x_correlation_id);
            return Ok(None);
        }
        let mut next = self
            .session_for(&credit.conversation_id, credit.x_correlation_id.clone())
            .and_then(|session| {
                session.build_deferred_turn(credit.turn_index + 1, Some(credit.num_turns), options)
            })?;
        // Chain the DAG identity forward from the credit, as in the
        // non-deferred arm above.
        next.agent_depth = credit.agent_depth;
        next.parent_correlation_id = credit.parent_correlation_id.clone();
        next.root_correlation_id = credit.root_correlation_id.clone();
        next.cache_bust = credit.cache_bust.clone();
        next.accounting = credit.accounting;
        Ok(Some(next))
    }

    fn root_session_for(
        &self,
        conversation_id: &str,
        x_correlation_id: String,
    ) -> anyhow::Result<SampledSession> {
        anyhow::ensure!(
            self.view
                .position_for_session(&crate::dataset::model::SessionId::from(conversation_id))
                .is_some(),
            "native dataset session {conversation_id:?} is not sampleable"
        );
        let marker = self
            .markers
            .as_ref()
            .map(|markers| markers.mint(conversation_id, Some(&x_correlation_id), None))
            .transpose()?
            .flatten();
        self.session_with_marker(conversation_id, Some(x_correlation_id), marker, None)
    }

    fn release_marker(&self, x_correlation_id: &str) {
        if let Some(markers) = &self.markers {
            markers.release(x_correlation_id);
        }
        // Retirement ends the session whether or not this run mints
        // cache-bust markers: the retained walking state belongs to the
        // retired session either way.
        self.retire_identity(x_correlation_id);
    }

    fn release_session(&self, x_correlation_id: &str) {
        self.sessions.borrow_mut().remove(x_correlation_id);
    }

    fn session_for(
        &self,
        conversation_id: &str,
        x_correlation_id: String,
    ) -> anyhow::Result<SampledSession> {
        self.session(conversation_id, Some(x_correlation_id))
    }
}

/// `Send + Sync` recipe for rebuilding a materializing conversation source
/// inside a worker thread. Built once per run by
/// `NativeDatasetConversationSource::worker_recipe`.
#[derive(Clone)]
pub struct WorkerMaterializationRecipe {
    view: crate::dataset::ResidentDatasetView,
    primary_model_name: String,
    materializer: std::sync::Arc<dyn crate::dataset::RequestMaterializer>,
    response_tokenizer: std::sync::Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    default_output_tokens: usize,
    cache_bust_media_uuids: bool,
}

impl WorkerMaterializationRecipe {
    /// Build the workers' materialization recipe directly from the resident view.
    ///
    /// Sampling and endpoint resolution stay local to their respective issuer and
    /// worker. This only retains immutable data that request materialization reads,
    /// so it never constructs a temporary conversation source or prepares static
    /// content again.
    #[allow(clippy::too_many_arguments)]
    pub fn from_resident_view(
        view: crate::dataset::ResidentDatasetView,
        primary_model_name: impl Into<String>,
        materializer: std::sync::Arc<dyn crate::dataset::RequestMaterializer>,
        response_tokenizer: std::sync::Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
        default_output_tokens: usize,
    ) -> Self {
        Self {
            view,
            primary_model_name: primary_model_name.into(),
            materializer,
            response_tokenizer,
            default_output_tokens,
            cache_bust_media_uuids: false,
        }
    }

    /// Carry the run's media-UUID suffix policy into worker-local rebuilding.
    pub fn with_cache_bust_media_uuids(mut self, enabled: bool) -> Self {
        self.cache_bust_media_uuids = enabled;
        self
    }

    /// Build this worker's materializer over its own prepared endpoint table.
    pub fn build(
        &self,
        endpoint_resolver: std::rc::Rc<dyn PreparedTurnEndpointResolver>,
    ) -> WorkerMaterializer {
        WorkerMaterializer {
            recipe: self.clone(),
            endpoint: NativeSessionEndpoint::Prepared {
                primary_model_name: self.primary_model_name.clone(),
                endpoint_resolver,
            },
            sessions: std::cell::RefCell::new(SessionCache::new("worker", Some(pins_live_history))),
            grpc_sessions: std::cell::RefCell::new(SessionCache::new(
                "worker_grpc",
                Some(pins_live_history),
            )),
            recovered_sessions: std::cell::Cell::new(0),
        }
    }
}

/// Return the retained state for `credit` and stamp it with `request_id`, or
/// `None` when the caller must build a fresh session. A turn 0 never resumes a
/// retained entry: under serial same-ID handoff it recovers an abandoned earlier
/// incarnation. This is not an admission guard for overlapping live incarnations;
/// the scheduler must serialize turns and keep concurrently live session IDs unique.
fn reuse_retained<T: Clone>(
    retained: &std::cell::RefCell<SessionCache<RetainedSession<T>>>,
    recovered_sessions: &std::cell::Cell<usize>,
    credit: &aiperf_core::model::exchange::credit::CreditIdentity,
    request_id: uuid::Uuid,
) -> Option<T> {
    let mut retained = retained.borrow_mut();
    if credit.turn_index == 0 {
        if retained.remove(&credit.x_correlation_id).is_some() {
            let count = recovered_sessions.get().saturating_add(1);
            recovered_sessions.set(count);
            if count == 1 {
                tracing::warn!(
                    session_id = %credit.x_correlation_id,
                    conversation_id = %credit.conversation_id,
                    recovered_sessions = count,
                    "worker materializer recovered retained session state on turn 0; further recoveries are debug-level"
                );
            } else {
                tracing::debug!(
                    session_id = %credit.x_correlation_id,
                    conversation_id = %credit.conversation_id,
                    recovered_sessions = count,
                    "worker materializer recovered retained session state on turn 0"
                );
            }
        }
        return None;
    }
    let entry = retained.get_mut(&credit.x_correlation_id)?;
    entry.generation = request_id;
    Some(entry.state.clone())
}

/// Admit successfully materialized state only when a continuation needs it.
/// Final-turn reconstruction and validation/formatting failures cannot evict
/// healthy peers. Existing entries remain until their terminal callback retires
/// them. Invalid caps still fail before retained state is returned.
fn retain_materialized<T>(
    retained: &std::cell::RefCell<SessionCache<RetainedSession<T>>>,
    credit: &aiperf_core::model::exchange::credit::CreditIdentity,
    request_id: uuid::Uuid,
    state: T,
    view: &crate::dataset::ResidentDatasetView,
) -> Result<(), SessionCacheCapError> {
    let mut retained = retained.borrow_mut();
    if credit.turn_index + 1 < credit.num_turns && retained.peek(&credit.x_correlation_id).is_none()
    {
        retained.insert(
            credit.x_correlation_id.clone(),
            RetainedSession {
                state,
                generation: request_id,
                requires_live_history: !matches!(
                    view.position_for_session(&crate::dataset::model::SessionId::from(
                        credit.conversation_id.as_str(),
                    ))
                    .and_then(|position| view.context_mode_at(position)),
                    Some(
                        crate::dataset::model::ConversationContextMode::MessageArrayWithResponses
                            | crate::dataset::model::ConversationContextMode::DeltasWithResponses
                    )
                ),
            },
        )?;
    }
    Ok(())
}

/// One retained worker-side conversation plus the request that last
/// materialized from it.
///
/// `generation` is the request UUID of the latest turn materialized from this
/// entry. Completion and failure callbacks for a dispatched turn can arrive
/// after the session was closed and a same-ID successor was materialized
/// (a gRPC dispatch is kept alive through bounded cleanup after
/// cancellation), so they act only when they name this generation.
struct RetainedSession<T> {
    state: T,
    generation: uuid::Uuid,
    /// Losing this state would discard live replies that authored rows cannot replace.
    requires_live_history: bool,
}

fn pins_live_history<T>(_key: &str, entry: &RetainedSession<T>) -> bool {
    entry.requires_live_history
}

/// A retained gRPC conversation: the erased session handle plus the concrete
/// backend that commits replies into it.
type RetainedGrpcSession = RetainedSession<(SampledSession, std::rc::Rc<NativeSessionBackend>)>;

/// Worker-local materialization of credits that carry only identity.
///
/// Holds the conversation sessions for the credits routed to this worker.
/// A session is stateful — [`crate::dataset::ConversationSession`] walks turns with
/// `advance_to`/`seek_to` and accumulates reply history — so a multi-turn
/// conversation's credits MUST all be routed to the same worker. Credit
/// dispatch pins them; a single-turn conversation needs no pinning and its
/// session is dropped as soon as its one turn is built.
///
/// Retained entries are keyed by runtime session id (`x_correlation_id`),
/// which fixed-schedule replay reuses across phases. A turn 0 that finds an
/// existing entry therefore starts a fresh session: within one session turn 0
/// is dispatched once under serial same-ID handoff. Callers must not interleave
/// live incarnations of an id: continuation materialization stamps the current
/// request UUID without validating which incarnation supplied that continuation.
pub struct WorkerMaterializer {
    recipe: WorkerMaterializationRecipe,
    endpoint: NativeSessionEndpoint,
    /// Live sessions keyed by runtime session id. Entries appear on a
    /// conversation's first turn and are removed on its last, on explicit
    /// close or discard, or when a later turn 0 replaces an abandoned one.
    /// Self-contained histories are LRU-evictable at [`SESSION_CACHE_MAX_ENTRIES_ENV`].
    /// Capture-dependent histories stay pinned until explicit lifecycle cleanup;
    /// if they exceed the target, retention is a labelled soft overflow.
    sessions: std::cell::RefCell<SessionCache<RetainedSession<SampledSession>>>,
    /// Concrete gRPC backends retained with their erased session handles so a
    /// routed conversation preserves its walker across turns. Uses the same
    /// history-dependent retention policy as [`Self::sessions`].
    grpc_sessions: std::cell::RefCell<SessionCache<RetainedGrpcSession>>,
    /// Cumulative recoveries, surfaced in logs; only the first recovery warns.
    recovered_sessions: std::cell::Cell<usize>,
}

impl WorkerMaterializer {
    /// Return the resident resolution view shared by this worker.
    pub fn resident_view(&self) -> &crate::dataset::ResidentDatasetView {
        &self.recipe.view
    }

    /// Sessions this worker's two caches evicted under cap pressure. The
    /// operator-visible record is each cache's one-shot labelled degraded
    /// warning; the total is read by tests.
    #[cfg(test)]
    fn session_cache_evictions(&self) -> u64 {
        self.sessions
            .borrow()
            .evicted()
            .saturating_add(self.grpc_sessions.borrow().evicted())
    }

    /// Materialize one identity-only credit into the fully built turn the
    /// issuer would otherwise have built.
    ///
    /// Byte-identical to the issuer-side path: it runs the same
    /// `NativeSessionBackend::build_turn_at` over the same lowered dataset and
    /// the same materializer, and this worker owns the conversation's session,
    /// so `advance_to` walks the same sequence it would have on the issuer.
    /// `request_id` becomes the retained session's generation.
    pub fn materialize(
        &self,
        credit: &aiperf_core::model::exchange::credit::CreditIdentity,
        request_id: uuid::Uuid,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> anyhow::Result<TurnToSend> {
        let session = self.session_for(credit, request_id)?;
        let turn = session.backend.build_turn_at(
            &session,
            credit.turn_index,
            Some(credit.num_turns),
            TurnBuildOptions {
                phase,
                cache_bust: aiperf_core::dispatch::turn::CacheBustBinding::Resolved(
                    credit.cache_bust.as_ref(),
                ),
                ..Default::default()
            },
        )?;
        // Admit only successfully materialized state: a cache-miss continuation
        // or a formatting failure must not evict another live conversation.
        // Self-contained authored history may still reconstruct on a cache miss.
        if credit.turn_index + 1 >= credit.num_turns {
            self.sessions.borrow_mut().remove(&credit.x_correlation_id);
        } else {
            retain_materialized(
                &self.sessions,
                credit,
                request_id,
                session,
                &self.recipe.view,
            )?;
        }
        Ok(turn)
    }

    /// Materialize one routed credit as an atomic byte-native gRPC operation.
    pub fn materialize_grpc(
        &self,
        credit: &aiperf_core::model::exchange::credit::CreditIdentity,
        request_id: uuid::Uuid,
        capture: aiperf_core::endpoints::RawCapturePolicy,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> anyhow::Result<(TurnToSend, aiperf_core::endpoints::PreparedGrpcOperation)> {
        let (session, backend) = self.grpc_session_for(credit, request_id)?;
        let (turn, operation) = backend
            .materialize_grpc(
                &session,
                credit.turn_index,
                credit.num_turns,
                request_id,
                capture,
                TurnBuildOptions {
                    phase,
                    cache_bust: aiperf_core::dispatch::turn::CacheBustBinding::Resolved(
                        credit.cache_bust.as_ref(),
                    ),
                    ..Default::default()
                },
            )
            .inspect_err(|_| self.discard_session(credit, request_id))?;
        retain_materialized(
            &self.grpc_sessions,
            credit,
            request_id,
            (session, backend),
            &self.recipe.view,
        )?;
        Ok((turn, operation))
    }

    /// Commit a routed terminal response before materializing its continuation.
    /// Produced assistant content is retained for successful and failed
    /// terminals and gRPC request cancellation; a contentless terminal stores
    /// no empty turn.
    ///
    /// A no-op unless `request_id` is the retained session's current
    /// generation: a late completion from a closed or replaced session must not
    /// splice its reply into, or release, a same-ID successor.
    pub async fn record_completed_response(
        &self,
        credit: &aiperf_core::model::exchange::credit::CreditIdentity,
        request_id: uuid::Uuid,
        response: aiperf_core::model::exchange::credit::TurnResponse,
        grpc_commit: Option<Box<aiperf_core::endpoints::GrpcSequenceCommit>>,
    ) -> anyhow::Result<()> {
        if credit.turn_index + 1 >= credit.num_turns {
            self.discard_session(credit, request_id);
            return Ok(());
        }
        let backend = self
            .grpc_sessions
            .borrow()
            .peek(&credit.x_correlation_id)
            .filter(|entry| entry.generation == request_id)
            .map(|entry| entry.state.1.clone());
        if let Some(backend) = backend {
            let response = backend.prepare_reply_capture(response).await?;
            // A pool await lets retirement or a replacement generation run.
            // Revalidate before mutating the retained session.
            if self
                .grpc_sessions
                .borrow()
                .peek(&credit.x_correlation_id)
                .is_some_and(|entry| entry.generation == request_id)
            {
                backend.record_completed_response(response, grpc_commit)?;
            }
        }
        Ok(())
    }

    /// Drop retained conversation state when terminal processing or an
    /// explicit close requires cleanup. Only the current `request_id`
    /// generation is removed; a stale ID leaves a same-ID successor untouched.
    pub fn discard_session(
        &self,
        credit: &aiperf_core::model::exchange::credit::CreditIdentity,
        request_id: uuid::Uuid,
    ) {
        let id = &credit.x_correlation_id;
        let mut sessions = self.sessions.borrow_mut();
        if sessions
            .peek(id)
            .is_some_and(|entry| entry.generation == request_id)
        {
            sessions.remove(id);
        }
        drop(sessions);
        let mut grpc_sessions = self.grpc_sessions.borrow_mut();
        if grpc_sessions
            .peek(id)
            .is_some_and(|entry| entry.generation == request_id)
        {
            grpc_sessions.remove(id);
        }
    }

    /// Drop all retained state for a retired runtime session, whatever its
    /// generation.
    ///
    /// `session_id` is the runtime session id, which every routed credit of
    /// the conversation carries as its `x_correlation_id`. This is the eager
    /// release for a session retired before its planned final turn; without
    /// it the entry stays until a same-ID turn 0 on this worker replaces it, or
    /// this worker exits. After routing releases its binding a replay may land
    /// on another worker and leave the old entry intact (see
    /// [`WorkerMaterializer`]). Callers must order it with the session's own
    /// work (session retirement, or in-order worker dequeue). Idempotent:
    /// unknown, already-completed, and never-started sessions are no-ops, and
    /// no other session's state is touched.
    pub fn close_session(&self, session_id: &str) {
        self.sessions.borrow_mut().remove(session_id);
        self.grpc_sessions.borrow_mut().remove(session_id);
    }

    /// The session this credit belongs to, created on its conversation's first
    /// turn and retained only while the conversation has turns left.
    fn session_for(
        &self,
        credit: &aiperf_core::model::exchange::credit::CreditIdentity,
        request_id: uuid::Uuid,
    ) -> anyhow::Result<SampledSession> {
        let reused = reuse_retained(&self.sessions, &self.recovered_sessions, credit, request_id);
        if let Some(session) = reused {
            return Ok(session);
        }
        self.build_session(credit)
    }

    fn grpc_session_for(
        &self,
        credit: &aiperf_core::model::exchange::credit::CreditIdentity,
        request_id: uuid::Uuid,
    ) -> anyhow::Result<(SampledSession, std::rc::Rc<NativeSessionBackend>)> {
        let reused = reuse_retained(
            &self.grpc_sessions,
            &self.recovered_sessions,
            credit,
            request_id,
        );
        if let Some(state) = reused {
            return Ok(state);
        }
        self.build_native_session(credit)
    }

    fn build_session(
        &self,
        credit: &aiperf_core::model::exchange::credit::CreditIdentity,
    ) -> anyhow::Result<SampledSession> {
        self.build_native_session(credit)
            .map(|(session, _backend)| session)
    }

    fn build_native_session(
        &self,
        credit: &aiperf_core::model::exchange::credit::CreditIdentity,
    ) -> anyhow::Result<(SampledSession, std::rc::Rc<NativeSessionBackend>)> {
        let id = crate::dataset::model::SessionId::from(credit.conversation_id.as_str());
        let resident_position = self.recipe.view.position_for_session(&id).ok_or_else(|| {
            anyhow::anyhow!(
                "routed credit names conversation {:?}, which this worker cannot materialize",
                credit.conversation_id
            )
        })?;
        let backend = std::rc::Rc::new(NativeSessionBackend {
            // Workers reconstruct the issuer's explicit request id via
            // format_current; this state never mints routed-credit identity.
            identity: NativeSessionIdentity {
                seed: 0,
                lane: 0,
                generation: 0,
                occurrence: 0,
                request_phases: std::rc::Rc::new([
                    "routed-credit:Warmup".into(),
                    "routed-credit:Profiling".into(),
                ]),
                mint: Default::default(),
            },
            cache_bust: credit.cache_bust.clone(),
            cache_bust_media_uuids: self.recipe.cache_bust_media_uuids,
            session: std::cell::RefCell::new(None),
            session_values: std::cell::RefCell::new(std::collections::BTreeMap::new()),
            resident_position,
            allows_response_chaining: NativeSessionBackend::resolve_response_chaining(
                &self.recipe.view,
                resident_position,
            ),
            view: self.recipe.view.clone(),
            session_id: id,
            endpoint: self.endpoint.clone(),
            materializer: self.recipe.materializer.clone(),
            response_tokenizer: self.recipe.response_tokenizer.clone(),
            segments: self.recipe.view.segments().clone(),
            default_output_tokens: self.recipe.default_output_tokens,
            defer_turn_bodies: false,
            // Arrival timing belongs to the issuer, not this byte-materializing worker.
            ignore_trace_delays: false,
        });
        let session = SampledSession {
            conversation_id: credit.conversation_id.clone(),
            x_correlation_id: credit.x_correlation_id.clone(),
            backend: backend.clone(),
        };
        Ok((session, backend))
    }
}

/// An additional root-session turn reservation could not be represented.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionTurnReservationError {
    /// The reserved turn total would exceed its integer representation.
    Overflow,
    /// The rollback would release a turn that was not reserved.
    Underflow,
}

impl std::fmt::Display for SessionTurnReservationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Overflow => "session turn reservation overflow",
            Self::Underflow => "session turn reservation underflow",
        })
    }
}

impl std::error::Error for SessionTurnReservationError {}

/// Lock-free-by-serialization counters for a single issuer loop.
#[derive(Default)]
pub struct CreditCounter {
    requests_sent: u64,
    root_requests_sent: u64,
    sent_sessions: u64,
    total_session_turns: u64,
    open_owner_sessions: u64,
    /// Root conversations ended early on a truncated turn.
    sessions_ended_on_truncation: u64,
    /// Turns never sent because their conversation ended early on a truncated
    /// turn.
    turns_skipped_on_truncation: u64,
    /// Request budget already attributed to earlier truncations that no send
    /// has consumed yet. Subtracted from the remaining budget so overlapping
    /// truncations before the next send cannot over-attribute.
    truncation_reserved_requests: u64,
}

impl CreditCounter {
    /// Admit one tree independently of its first original request position.
    ///
    /// Zero remaining root turns is valid for a rootless tree. No wire request
    /// is counted here. Duration and cancellation admission remain issuer-owned.
    pub fn admit_tree_owner(
        &mut self,
        remaining_root_turns: u64,
        stop: &crate::timing::StopConfig,
    ) -> Result<(), crate::timing::phase::PhaseProgressError> {
        use crate::timing::phase::PhaseProgressError as Error;
        if stop
            .expected_num_sessions
            .is_some_and(|limit| self.sent_sessions >= limit)
            || stop
                .total_expected_requests
                .is_some_and(|limit| self.requests_sent >= limit)
        {
            return Err(Error::TreeAdmissionClosed);
        }
        let sessions = self
            .sent_sessions
            .checked_add(1)
            .ok_or(Error::SessionCountOverflow)?;
        let turns = self
            .total_session_turns
            .checked_add(remaining_root_turns)
            .ok_or(Error::SessionTurnOverflow)?;
        let owners = self
            .open_owner_sessions
            .checked_add(1)
            .ok_or(Error::OwnerSessionOverflow)?;
        self.sent_sessions = sessions;
        self.total_session_turns = turns;
        self.open_owner_sessions = owners;
        Ok(())
    }

    /// Roll back an admission before that owner issues any request.
    ///
    /// The caller owns the corresponding admission; other owners are unchanged.
    /// All validation precedes mutation so a failed mirror acquisition is atomic.
    pub fn rollback_tree_owner(
        &mut self,
        remaining_root_turns: u64,
    ) -> Result<(), crate::timing::phase::PhaseProgressError> {
        use crate::timing::phase::PhaseProgressError as Error;
        let sessions = self
            .sent_sessions
            .checked_sub(1)
            .ok_or(Error::SessionCountUnderflow)?;
        let turns = self
            .total_session_turns
            .checked_sub(remaining_root_turns)
            .ok_or(Error::SessionTurnUnderflow)?;
        let owners = self
            .open_owner_sessions
            .checked_sub(1)
            .ok_or(Error::OwnerSessionUnderflow)?;
        self.sent_sessions = sessions;
        self.total_session_turns = turns;
        self.open_owner_sessions = owners;
        Ok(())
    }

    /// Count an admitted owner's root request without starting another session.
    ///
    /// This sibling leaves the ordinary dataset counter hot path unchanged.
    /// Session finality belongs to owner retirement, never physical turn finality.
    pub fn increment_sent_owned_root(
        &mut self,
        stop: &crate::timing::StopConfig,
    ) -> Result<(u64, bool), crate::timing::phase::PhaseProgressError> {
        use crate::timing::phase::PhaseProgressError as Error;
        if self.open_owner_sessions == 0 {
            return Err(Error::OwnerSessionUnderflow);
        }
        let credit_id = self.requests_sent;
        let requests = self
            .requests_sent
            .checked_add(1)
            .ok_or(Error::RequestCountOverflow)?;
        let roots = self
            .root_requests_sent
            .checked_add(1)
            .ok_or(Error::RequestCountOverflow)?;
        if roots > self.total_session_turns {
            return Err(Error::SessionTurnUnderflow);
        }
        if self.truncation_reserved_requests > 0 {
            self.truncation_reserved_requests -= 1;
        }
        self.requests_sent = requests;
        self.root_requests_sent = roots;
        Ok((
            credit_id,
            stop.total_expected_requests
                .is_some_and(|limit| requests >= limit),
        ))
    }

    /// Retire an explicitly admitted tree, even when it issued zero root requests.
    /// The caller's lease enforces exactly-once retirement after child settlement.
    pub fn retire_tree_owner(
        &mut self,
        planned: u64,
        issued: u64,
        stop: &crate::timing::StopConfig,
    ) -> Result<RetireOutcome, RetireError> {
        if issued > planned || planned - issued > self.total_session_turns {
            return Err(RetireError::Underflow {
                planned,
                issued,
                remaining: self.total_session_turns,
            });
        }
        let owners = self
            .open_owner_sessions
            .checked_sub(1)
            .ok_or(RetireError::OwnerSessionUnderflow)?;
        self.total_session_turns -= planned - issued;
        self.open_owner_sessions = owners;
        Ok(RetireOutcome {
            is_sending_complete: self.is_sending_complete(stop),
        })
    }

    /// Hold a root owner live without reserving an additional wire turn.
    pub fn open_owner_session(&mut self) -> Result<(), crate::timing::phase::PhaseProgressError> {
        self.open_owner_sessions = self
            .open_owner_sessions
            .checked_add(1)
            .ok_or(crate::timing::phase::PhaseProgressError::OwnerSessionOverflow)?;
        Ok(())
    }

    /// Release one live owner; failure leaves the counter unchanged.
    pub fn close_owner_session(&mut self) -> Result<(), crate::timing::phase::PhaseProgressError> {
        self.open_owner_sessions = self
            .open_owner_sessions
            .checked_sub(1)
            .ok_or(crate::timing::phase::PhaseProgressError::OwnerSessionUnderflow)?;
        Ok(())
    }

    /// Reserve an additional root-session wire turn without issuing a request.
    ///
    /// Retry admission extends an already-started session's initial reservation.
    /// Failure leaves all counters unchanged.
    pub fn reserve_session_turn(&mut self) -> Result<(), SessionTurnReservationError> {
        self.total_session_turns = self
            .total_session_turns
            .checked_add(1)
            .ok_or(SessionTurnReservationError::Overflow)?;
        Ok(())
    }

    /// Roll back one additional root-session reservation after refused issuance.
    ///
    /// Request and session counts are unchanged; failure leaves the reservation
    /// unchanged too. The caller owns the reservation it rolls back.
    pub fn release_session_turn(&mut self) -> Result<(), SessionTurnReservationError> {
        self.total_session_turns = self
            .total_session_turns
            .checked_sub(1)
            .ok_or(SessionTurnReservationError::Underflow)?;
        Ok(())
    }

    /// Increment sent counters and return `(credit_id, is_final_credit)`.
    pub fn increment_sent(
        &mut self,
        turn: &TurnToSend,
        stop: &crate::timing::StopConfig,
    ) -> (u64, bool) {
        let credit_id = self.requests_sent;
        let new_sent = self.requests_sent + 1;
        let new_root_sent = self.root_requests_sent + 1;
        let mut new_sessions = self.sent_sessions;
        let mut new_total_turns = self.total_session_turns;

        if turn.turn_index == 0 {
            new_sessions += 1;
            new_total_turns += turn.num_turns as u64;
        }

        let is_final_credit = stop
            .total_expected_requests
            .is_some_and(|total| new_sent >= total)
            || stop.expected_num_sessions.is_some_and(|expected| {
                new_sessions >= expected && new_root_sent >= new_total_turns
            });

        // A real send consumes one request of any budget an earlier truncation
        // reserved, so a later truncation cannot re-attribute it.
        if self.truncation_reserved_requests > 0 {
            self.truncation_reserved_requests -= 1;
        }
        self.requests_sent = new_sent;
        self.root_requests_sent = new_root_sent;
        self.sent_sessions = new_sessions;
        self.total_session_turns = new_total_turns;

        (credit_id, is_final_credit)
    }

    /// The DAG-child arm of issuance accounting, mirroring Python's child
    /// branch: the child bumps the wire-request counter (pinned ai-dynamo/aiperf @ 30e1005d6)
    /// only — never `root_requests_sent`, `sent_sessions` or
    /// `total_session_turns`, because it inherits its parent's session slot —
    /// and flips the final-credit signal only when this increment crosses the
    /// request-count cap. Python gates both effects on
    /// `counts_as_request = not no_request`; every Rust turn sends a request
    /// (there is no virtual `no_request` credit), so the qualifier holds
    /// trivially. A child's turn 0 starts no session, exactly as Python's
    /// child branch returns before the `turn_index == 0 or is_session_start`
    /// test.
    ///
    /// This is a sibling selected by the caller
    /// (`ScheduledRuntime::issue_turn_internal` matches
    /// `TurnToSend.accounting`), not a branch inside [`Self::increment_sent`]:
    /// an in-function check reads the turn's accounting byte once per issued
    /// turn, and that byte sits on a cache line the root arm never otherwise
    /// touches — measured on the bench protocol as a +51.8% regression
    /// (primary B/H×3 run; +35% on the same-CGU smoke pair) on this ~1 ns/call
    /// dataset hot path. Keeping the root entry free of that check keeps the
    /// cost off the root path structurally.
    pub fn increment_sent_dag_child(&mut self, stop: &crate::timing::StopConfig) -> (u64, bool) {
        let credit_id = self.requests_sent;
        let new_sent = self.requests_sent + 1;
        let is_final_credit = stop
            .total_expected_requests
            .is_some_and(|total| new_sent >= total);
        if self.truncation_reserved_requests > 0 {
            self.truncation_reserved_requests -= 1;
        }
        self.requests_sent = new_sent;
        (credit_id, is_final_credit)
    }

    /// Snapshot counters as a StopChecker `RunState`.
    pub fn run_state(&self, started_at_ns: i64, sending_complete: bool) -> crate::timing::RunState {
        crate::timing::RunState {
            requests_sent: self.requests_sent,
            root_requests_sent: self.root_requests_sent,
            sent_sessions: self.sent_sessions,
            total_session_turns: self.total_session_turns,
            open_owner_sessions: self.open_owner_sessions,
            cancelled: false,
            sending_complete,
            started_at_ns,
        }
    }

    /// Retire one session's unissued turns from the reservation.
    ///
    /// The request-plane retirement rule: `issued == 0` (a turn-0 refusal, or
    /// no turn issued) is a no-op because [`Self::increment_sent`] adds a
    /// session's planned turns only on a successful turn 0; `issued ==
    /// planned` is a no-op because the final turn already settled the
    /// reservation. Only `0 < issued < planned` releases the unsent
    /// `planned - issued` turns and re-evaluates the final-credit predicate
    /// with the `increment_sent` formula against the runtime's own stop, so a
    /// `SessionCount` run whose last session closes early completes instead of
    /// hanging. All arithmetic is checked: retiring more turns than remain is
    /// [`RetireError::Underflow`], never an underflow.
    pub fn retire_session(
        &mut self,
        planned: u64,
        issued: u64,
        stop: &crate::timing::StopConfig,
    ) -> Result<RetireOutcome, RetireError> {
        if issued > planned {
            return Err(RetireError::Underflow {
                planned,
                issued,
                remaining: self.total_session_turns,
            });
        }
        let unsent = planned - issued;
        if issued == 0 || unsent == 0 {
            return Ok(RetireOutcome::default());
        }
        if unsent > self.total_session_turns {
            return Err(RetireError::Underflow {
                planned,
                issued,
                remaining: self.total_session_turns,
            });
        }
        self.total_session_turns -= unsent;
        Ok(RetireOutcome {
            is_sending_complete: self.is_sending_complete(stop),
        })
    }

    /// Account for a root conversation that ends before its authored final turn
    /// because one turn was truncated at the output-token cap.
    ///
    /// The conversation's unsent turns leave the session-turn reservation so the
    /// session-target predicate (`root_requests_sent >= total_session_turns`)
    /// stays satisfiable, and the early end is attributed to truncation. Mirrors
    /// the oracle's `CreditCounter.end_session_early`
    /// (`credit_counter.py`): under a request cap
    /// the attributed turns are capped at the remaining request budget, net of
    /// budget already claimed by earlier truncations that no send has consumed
    /// yet. Turns the stop condition would never have sent are not a cost of
    /// truncation, so counting them would overstate it.
    ///
    /// Failure leaves every counter unchanged.
    pub fn end_session_early(
        &mut self,
        skipped_turns: u64,
        stop: &crate::timing::StopConfig,
    ) -> Result<RetireOutcome, RetireError> {
        if skipped_turns > self.total_session_turns {
            return Err(RetireError::TruncationReleaseUnderflow {
                skipped: skipped_turns,
                remaining: self.total_session_turns,
            });
        }
        let attributable_turns = match stop.total_expected_requests {
            None => skipped_turns,
            Some(cap) => skipped_turns.min(
                cap.saturating_sub(self.requests_sent)
                    .saturating_sub(self.truncation_reserved_requests),
            ),
        };
        if attributable_turns > 0 {
            self.sessions_ended_on_truncation = self.sessions_ended_on_truncation.saturating_add(1);
            self.turns_skipped_on_truncation = self
                .turns_skipped_on_truncation
                .saturating_add(attributable_turns);
            if stop.total_expected_requests.is_some() {
                self.truncation_reserved_requests = self
                    .truncation_reserved_requests
                    .saturating_add(attributable_turns);
            }
        }
        self.total_session_turns -= skipped_turns;
        Ok(RetireOutcome {
            is_sending_complete: self.is_sending_complete(stop),
        })
    }

    /// Root conversations ended early on a truncated turn.
    pub fn sessions_ended_on_truncation(&self) -> u64 {
        self.sessions_ended_on_truncation
    }

    /// Turns never sent because their conversation ended early on a truncated
    /// turn.
    pub fn turns_skipped_on_truncation(&self) -> u64 {
        self.turns_skipped_on_truncation
    }

    /// Whether the counters have reached `stop`'s sending bound: the
    /// request-count cap, or every session started with all of its root turns
    /// sent — the `is_final_credit` predicate of [`Self::increment_sent`]
    /// (Python `CreditCounter.increment_sent`) evaluated on the current state.
    pub fn is_sending_complete(&self, stop: &crate::timing::StopConfig) -> bool {
        stop.total_expected_requests
            .is_some_and(|total| self.requests_sent >= total)
            || stop.expected_num_sessions.is_some_and(|expected| {
                self.sent_sessions >= expected
                    && self.root_requests_sent >= self.total_session_turns
                    && self.open_owner_sessions == 0
            })
    }

    /// Number of issued requests.
    pub fn requests_sent(&self) -> u64 {
        self.requests_sent
    }

    /// Number of started runtime sessions.
    pub fn sent_sessions(&self) -> u64 {
        self.sent_sessions
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::loaders::LoaderRegistry;
    use crate::dataset::loaders::compose::ComposeConfig;
    use crate::dataset::model::ConversationContextMode;
    use crate::dataset::{DatasetSource, LoadConfig};
    use crate::multiturn::authored_turn::{AuthoredTurn, AuthoredTurnStamp, authored_turn};
    use aiperf_core::endpoints::RawCapturePolicy;
    use aiperf_core::grpc_protocols::vllm::{GenerateRequest, generate_request};
    use aiperf_core::rng::RngRoot;
    use prost::Message;
    use serde_json::json;
    use std::cell::Cell;

    fn counter_test_turn(turn_index: usize, planned_turns: usize) -> TurnToSend {
        authored_turn(
            AuthoredTurnStamp {
                session_id: "session".to_string(),
                correlation_id: "session".to_string(),
                turn_index,
                planned_turns,
                is_owner_managed: false,
            },
            AuthoredTurn {
                endpoint: TurnEndpoint::Prepared(
                    aiperf_core::model::exchange::credit::PreparedEndpointReference {
                        key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(
                            0,
                        ),
                        endpoint_id: aiperf_core::registry::registry_id::RegistryId::new("chat")
                            .unwrap(),
                    },
                ),
                request_body: None,
                request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
                effective_model: None,
                input_length: 1,
                max_output_tokens: 1,
                is_streaming: false,
                response_capture: ResponseCapture::Auto,
            },
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            uuid::Uuid::from_u128(turn_index as u128 + 1),
        )
    }

    #[test]
    fn owner_session_liveness_is_checked_and_does_not_reserve_turns() {
        let mut counter = CreditCounter::default();
        assert_eq!(
            counter.close_owner_session(),
            Err(crate::timing::phase::PhaseProgressError::OwnerSessionUnderflow)
        );
        counter.open_owner_session().unwrap();
        assert_eq!(counter.run_state(0, false).open_owner_sessions, 1);
        assert_eq!(counter.total_session_turns, 0);
        counter.close_owner_session().unwrap();
        assert_eq!(counter.run_state(0, false).open_owner_sessions, 0);
        counter.open_owner_sessions = u64::MAX;
        assert_eq!(
            counter.open_owner_session(),
            Err(crate::timing::phase::PhaseProgressError::OwnerSessionOverflow)
        );
        assert_eq!(counter.open_owner_sessions, u64::MAX);
    }

    #[test]
    fn additional_session_turn_reservation_is_checked_and_reversible() {
        let mut counter = CreditCounter::default();
        assert_eq!(
            counter.release_session_turn(),
            Err(SessionTurnReservationError::Underflow)
        );
        assert_eq!(counter.total_session_turns, 0);
        assert_eq!(counter.reserve_session_turn(), Ok(()));
        assert_eq!(counter.total_session_turns, 1);
        assert_eq!(counter.requests_sent, 0);
        assert_eq!(counter.root_requests_sent, 0);
        assert_eq!(counter.sent_sessions, 0);
        assert_eq!(counter.release_session_turn(), Ok(()));
        assert_eq!(counter.total_session_turns, 0);
        counter.total_session_turns = u64::MAX;
        assert_eq!(
            counter.reserve_session_turn(),
            Err(SessionTurnReservationError::Overflow)
        );
        assert_eq!(counter.total_session_turns, u64::MAX);
    }

    #[test]
    fn retire_session_noops_on_turn_zero_refusal_and_full_length() {
        let stop = crate::timing::StopConfig::default();
        let mut counter = CreditCounter::default();
        counter.increment_sent(&counter_test_turn(0, 3), &stop);
        counter.increment_sent(&counter_test_turn(1, 3), &stop);
        let before = counter.run_state(0, false);
        // issued == 0: a turn-0 refusal never reached increment_sent.
        assert_eq!(
            counter.retire_session(3, 0, &stop),
            Ok(RetireOutcome::default())
        );
        assert_eq!(counter.run_state(0, false), before);
        // issued == planned on another session: the final turn already settled.
        assert_eq!(
            counter.retire_session(2, 2, &stop),
            Ok(RetireOutcome::default())
        );
        assert_eq!(counter.run_state(0, false), before);
    }

    #[test]
    fn retire_session_releases_unsent_turns_and_reevaluates_bounds() {
        let stop = crate::timing::StopConfig {
            expected_num_sessions: Some(2),
            ..crate::timing::StopConfig::default()
        };
        let mut counter = CreditCounter::default();
        counter.increment_sent(&counter_test_turn(0, 3), &stop);
        counter.increment_sent(&counter_test_turn(1, 3), &stop);
        // A second session must still be admittable: the retirement below does
        // not count as one.
        counter.increment_sent(&counter_test_turn(0, 1), &stop);
        let outcome = counter.retire_session(3, 2, &stop).unwrap();
        // Session one's reservation shrinks 3 -> 2; with one single-turn
        // session admitted, root_requests_sent (3) reaches total_session_turns
        // (3) while sent_sessions (2) reaches the bound.
        assert!(outcome.is_sending_complete);
        let state = counter.run_state(0, false);
        assert_eq!(state.total_session_turns, 3);
        assert_eq!(state.sent_sessions, 2);
        assert_eq!(state.root_requests_sent, 3);
    }

    fn truncation_credit(
        turn_index: usize,
        num_turns: usize,
        agent_depth: u32,
    ) -> aiperf_core::model::exchange::credit::IssuedCredit {
        aiperf_core::model::exchange::credit::IssuedCredit::new(
            0,
            0,
            uuid::Uuid::nil(),
            "conversation".into(),
            "session".into(),
            "request".into(),
            turn_index,
            num_turns,
            1,
            None,
            16,
            None,
            None,
            agent_depth,
            None,
            None,
            aiperf_core::model::exchange::credit::TurnAccounting::Session,
        )
    }

    fn truncation_outcome(
        finish_reason: Option<&str>,
        errored: bool,
    ) -> aiperf_core::model::exchange::measure::TurnDispatchOutcome {
        use aiperf_core::model::exchange::measure::CompletionError;
        aiperf_core::model::exchange::measure::TurnDispatchOutcome {
            completion_error: if errored {
                CompletionError::Present
            } else {
                CompletionError::Absent
            },
            start_ns: 0,
            end_ns: 1,
            last_content_ns: None,
            terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            response_text: "cut off".into(),
            model_response: aiperf_core::model::exchange::measure::ModelResponseMetadata {
                finish_reason: finish_reason.map(str::to_owned),
                truncated: finish_reason == Some("length"),
                ..Default::default()
            },
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: Some(3),
            http: aiperf_core::model::exchange::measure::RequestTrace::default(),
        }
    }

    #[test]
    fn truncation_ends_only_an_enabled_non_final_error_free_root_turn() {
        let truncated = truncation_outcome(Some("length"), false);
        // The headline case: enabled, root, non-final, truncated.
        assert!(ends_conversation_on_truncation(
            true,
            &truncation_credit(1, 3, 0),
            &truncated
        ));
        // Disabled by the dataset.
        assert!(!ends_conversation_on_truncation(
            false,
            &truncation_credit(1, 3, 0),
            &truncated
        ));
        // A DAG child's lifecycle belongs to the branch orchestrator.
        assert!(!ends_conversation_on_truncation(
            true,
            &truncation_credit(1, 3, 1),
            &truncated
        ));
        // The final turn has nothing left to skip.
        assert!(!ends_conversation_on_truncation(
            true,
            &truncation_credit(2, 3, 0),
            &truncated
        ));
        // An errored reply is never a truncation.
        assert!(!ends_conversation_on_truncation(
            true,
            &truncation_credit(1, 3, 0),
            &truncation_outcome(Some("length"), true)
        ));
        // A normal stop reason does not end the conversation.
        assert!(!ends_conversation_on_truncation(
            true,
            &truncation_credit(1, 3, 0),
            &truncation_outcome(Some("stop"), false)
        ));
    }

    #[test]
    fn skipped_turns_are_the_authored_remainder_after_the_truncated_turn() {
        assert_eq!(turns_skipped_on_truncation(&truncation_credit(1, 4, 0)), 2);
        assert_eq!(turns_skipped_on_truncation(&truncation_credit(0, 1, 0)), 0);
    }

    #[test]
    fn end_session_early_releases_unsent_turns_and_counts_the_truncation() {
        let stop = crate::timing::StopConfig {
            expected_num_sessions: Some(1),
            ..crate::timing::StopConfig::default()
        };
        let mut counter = CreditCounter::default();
        counter.increment_sent(&counter_test_turn(0, 4), &stop);
        counter.increment_sent(&counter_test_turn(1, 4), &stop);
        assert_eq!(counter.run_state(0, false).total_session_turns, 4);
        assert_eq!(counter.sessions_ended_on_truncation(), 0);

        // Turn 1 was truncated: turns 2 and 3 are never sent.
        let outcome = counter.end_session_early(2, &stop).unwrap();
        let state = counter.run_state(0, false);
        assert_eq!(state.total_session_turns, 2);
        assert_eq!(state.root_requests_sent, 2);
        // The session bound is now satisfiable instead of hanging.
        assert!(outcome.is_sending_complete);
        assert_eq!(counter.sessions_ended_on_truncation(), 1);
        assert_eq!(counter.turns_skipped_on_truncation(), 2);
    }

    #[test]
    fn end_session_early_caps_attributed_turns_at_the_remaining_request_budget() {
        // Under a request cap, turns the stop condition would never have sent
        // are not a cost of truncation. One of three budgeted requests is sent,
        // so only two of the four unsent turns are attributable — but all four
        // leave the session-turn reservation.
        let stop = crate::timing::StopConfig {
            total_expected_requests: Some(3),
            ..crate::timing::StopConfig::default()
        };
        let mut counter = CreditCounter::default();
        counter.increment_sent(&counter_test_turn(0, 5), &stop);
        counter.end_session_early(4, &stop).unwrap();
        assert_eq!(counter.turns_skipped_on_truncation(), 2);
        assert_eq!(counter.sessions_ended_on_truncation(), 1);
        assert_eq!(counter.run_state(0, false).total_session_turns, 1);
    }

    #[test]
    fn overlapping_truncations_do_not_re_attribute_reserved_budget() {
        // Two truncations before the next send must not both claim the same
        // remaining budget: the first reserves it, the second sees none left.
        let stop = crate::timing::StopConfig {
            total_expected_requests: Some(3),
            ..crate::timing::StopConfig::default()
        };
        let mut counter = CreditCounter::default();
        counter.increment_sent(&counter_test_turn(0, 5), &stop);
        counter.end_session_early(2, &stop).unwrap();
        counter.end_session_early(2, &stop).unwrap();
        assert_eq!(counter.turns_skipped_on_truncation(), 2);
        assert_eq!(counter.sessions_ended_on_truncation(), 1);
    }

    #[test]
    fn end_session_early_underflow_is_an_error_not_a_wraparound() {
        let stop = crate::timing::StopConfig::default();
        let mut counter = CreditCounter::default();
        counter.increment_sent(&counter_test_turn(0, 2), &stop);
        assert_eq!(
            counter.end_session_early(3, &stop),
            Err(RetireError::TruncationReleaseUnderflow {
                skipped: 3,
                remaining: 2,
            })
        );
        assert_eq!(counter.run_state(0, false).total_session_turns, 2);
        assert_eq!(counter.sessions_ended_on_truncation(), 0);
        assert_eq!(counter.turns_skipped_on_truncation(), 0);
    }

    #[test]
    fn retire_session_underflow_is_an_error_not_a_wraparound() {
        let stop = crate::timing::StopConfig::default();
        let mut counter = CreditCounter::default();
        counter.increment_sent(&counter_test_turn(0, 2), &stop);
        assert_eq!(
            counter.retire_session(4, 1, &stop),
            Err(RetireError::Underflow {
                planned: 4,
                issued: 1,
                remaining: 2,
            })
        );
        assert_eq!(
            counter.retire_session(1, 2, &stop),
            Err(RetireError::Underflow {
                planned: 1,
                issued: 2,
                remaining: 2,
            })
        );
        assert_eq!(counter.run_state(0, false).total_session_turns, 2);
    }

    #[test]
    fn increment_sent_dag_child_bumps_only_the_wire_counter() {
        // Python oracle at 30e1005d6: the
        // child arm bumps `_requests_sent` only; `_root_requests_sent`,
        // `_sent_sessions` and `_total_session_turns` stay untouched, even on
        // the child's own turn 0 (the child branch returns before Python's
        // session-start test).
        let stop = crate::timing::StopConfig::default();
        let mut counter = CreditCounter::default();
        counter.increment_sent(&counter_test_turn(0, 2), &stop);
        let before = counter.run_state(0, false);

        let (credit_id, is_final_credit) = counter.increment_sent_dag_child(&stop);

        let after = counter.run_state(0, false);
        assert_eq!(after.requests_sent, before.requests_sent + 1);
        assert_eq!(after.root_requests_sent, before.root_requests_sent);
        assert_eq!(after.sent_sessions, before.sent_sessions);
        assert_eq!(after.total_session_turns, before.total_session_turns);
        // Credit ids stay dense across the shared root/child sequence: Rust has
        // no virtual `no_request` credit, so the pre-increment wire count is
        // Python's `_dispatch_seq`.
        assert_eq!(credit_id, before.requests_sent);
        assert!(!is_final_credit);
    }

    #[test]
    fn increment_sent_dag_child_flips_final_credit_only_at_the_request_cap() {
        // The request-count cap is a global wire cap the child honors; the
        // session-target arm never fires on a child because the child moves no
        // session counter.
        let stop = crate::timing::StopConfig {
            total_expected_requests: Some(3),
            ..crate::timing::StopConfig::default()
        };
        let mut counter = CreditCounter::default();
        assert!(!counter.increment_sent(&counter_test_turn(0, 1), &stop).1);
        assert!(!counter.increment_sent_dag_child(&stop).1, "below the cap");
        assert!(
            counter.increment_sent_dag_child(&stop).1,
            "the child increment crossing the request cap flips is_final_credit"
        );

        // Session-capped only: the root's first turn leaves the session target
        // unreached (1 of 2 planned root turns sent); a child increment must
        // not satisfy it — only the root's continuation does.
        let stop = crate::timing::StopConfig {
            expected_num_sessions: Some(1),
            ..crate::timing::StopConfig::default()
        };
        let mut counter = CreditCounter::default();
        assert!(!counter.increment_sent(&counter_test_turn(0, 2), &stop).1);
        assert!(
            !counter.increment_sent_dag_child(&stop).1,
            "a child never satisfies the session target"
        );
        let state = counter.run_state(0, false);
        assert_eq!(state.root_requests_sent, 1);
        assert_eq!(state.total_session_turns, 2);
        assert!(
            counter.increment_sent(&counter_test_turn(1, 2), &stop).1,
            "the root continuation satisfies the session target"
        );
    }

    pub(super) fn chat_resolver() -> std::rc::Rc<dyn PreparedTurnEndpointResolver> {
        let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
        let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap();
        let endpoint = registry
            .prepare(
                &endpoint_id,
                aiperf_core::endpoints::RawEndpointConfig {
                    streaming: true,
                    use_server_token_count: true,
                    ..aiperf_core::endpoints::RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
        let key = table.push(endpoint).unwrap();
        std::rc::Rc::new(
            PreparedEndpointTableResolver::single(
                std::rc::Rc::new(table),
                aiperf_core::model::exchange::credit::PreparedEndpointReference {
                    key,
                    endpoint_id,
                },
            )
            .unwrap(),
        )
    }

    fn vllm_grpc_resolver() -> std::rc::Rc<dyn PreparedTurnEndpointResolver> {
        let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
        let endpoint_id =
            aiperf_core::registry::registry_id::RegistryId::new("vllm_grpc_generate").unwrap();
        let endpoint = registry
            .prepare(
                &endpoint_id,
                aiperf_core::endpoints::RawEndpointConfig {
                    streaming: true,
                    ..aiperf_core::endpoints::RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
        let key = table.push(endpoint).unwrap();
        std::rc::Rc::new(
            PreparedEndpointTableResolver::single(
                std::rc::Rc::new(table),
                aiperf_core::model::exchange::credit::PreparedEndpointReference {
                    key,
                    endpoint_id,
                },
            )
            .unwrap(),
        )
    }

    async fn sglang_commit_worker(endpoint: &str, mode: &str) -> WorkerMaterializer {
        let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new(endpoint).unwrap();
        let prepared = aiperf_core::endpoints::EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &endpoint_id,
                aiperf_core::endpoints::RawEndpointConfig {
                    streaming: true,
                    extra: Some(serde_json::Map::from_iter([(
                        "stream_output_mode".into(),
                        json!(mode),
                    )])),
                    ..Default::default()
                },
            )
            .unwrap();
        let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
        let key = table.push(prepared).unwrap();
        let resolver: std::rc::Rc<dyn PreparedTurnEndpointResolver> = std::rc::Rc::new(
            PreparedEndpointTableResolver::single(
                std::rc::Rc::new(table),
                aiperf_core::model::exchange::credit::PreparedEndpointReference {
                    key,
                    endpoint_id,
                },
            )
            .unwrap(),
        );
        let turns = if endpoint == "sglang_runtime_v1_generate" {
            json!([{"raw_token_ids":[101,102],"output_length":4},{"raw_token_ids":[103],"output_length":4}])
        } else {
            json!([{"text":"question one","output_length":4},{"text":"question two","output_length":4}])
        };
        let mut compose = ComposeConfig::new("test-model", RngRoot::new(Some(1)));
        compose.default_context_mode =
            crate::dataset::model::ConversationContextMode::DeltasWithoutResponses;
        let dataset = LoaderRegistry::with_core_formats()
            .unwrap()
            .build_dataset(
                Some("multi_turn"),
                &LoadConfig::new(DatasetSource::Inline(
                    json!([{"session_id":"grpc-session","turns":turns}]),
                )),
                &compose,
                &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let resident = prepare_resident_dataset(
            dataset,
            resolver.as_ref(),
            "test-model",
            &DEFAULT_RESIDENT_DATASET_LOWERER,
        )
        .unwrap();
        WorkerMaterializationRecipe::from_resident_view(
            crate::dataset::ResidentDatasetView::full(resident),
            "test-model",
            std::sync::Arc::new(crate::dataset::EndpointRequestMaterializer),
            std::sync::Arc::new(aiperf_core::tokenizers::RequestPathTripwireTokenizer),
            4,
        )
        .build(resolver)
    }

    #[tokio::test]
    async fn sglang_native_commits_replay_typed_turns_not_artifact_json() {
        for endpoint in [
            "sglang_runtime_v1_generate",
            "sglang_runtime_v1_text_generate",
        ] {
            for (mode, capture) in [
                ("cumulative", RawCapturePolicy::Disabled),
                ("cumulative", RawCapturePolicy::Enabled),
                ("incremental", RawCapturePolicy::Disabled),
                ("incremental", RawCapturePolicy::Enabled),
            ] {
                for empty in [false, true] {
                    let worker = sglang_commit_worker(endpoint, mode).await;
                    worker
                        .materialize_grpc(
                            &grpc_credit(0),
                            uuid::Uuid::nil(),
                            capture,
                            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                        )
                        .unwrap();
                    let mut response = grpc_response("artifact-only");
                    response.assistant_message =
                        Some(json!({"role":"assistant","content":"artifact-only"}));
                    let mut reply = aiperf_core::endpoints::models::Turn {
                        role: Some("assistant".into()),
                        ..Default::default()
                    };
                    if endpoint == "sglang_runtime_v1_generate" {
                        reply.raw_token_ids = Some(vec![201, 202]);
                    } else {
                        reply.texts = vec![aiperf_core::endpoints::models::Media::new(vec![
                            "assistant answer".into(),
                        ])];
                    }
                    worker
                        .record_completed_response(
                            &grpc_credit(0),
                            uuid::Uuid::nil(),
                            response,
                            Some(Box::new(aiperf_core::endpoints::GrpcSequenceCommit {
                                assistant_turn: (!empty).then_some(reply),
                            })),
                        )
                        .await
                        .unwrap();
                    let (_, operation) = worker
                        .materialize_grpc(
                            &grpc_credit(1),
                            uuid::Uuid::from_u128(1),
                            capture,
                            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                        )
                        .unwrap();
                    let wire = operation.request().messages()[0].clone();
                    if endpoint == "sglang_runtime_v1_generate" {
                        let request =
                            aiperf_core::grpc_protocols::sglang::GenerateRequest::decode(wire)
                                .unwrap();
                        assert_eq!(
                            request.input_ids,
                            if empty {
                                vec![101, 102, 103]
                            } else {
                                vec![101, 102, 201, 202, 103]
                            }
                        );
                    } else {
                        let request =
                            aiperf_core::grpc_protocols::sglang::TextGenerateRequest::decode(wire)
                                .unwrap();
                        assert_eq!(
                            request.text,
                            if empty {
                                "question one\nquestion two"
                            } else {
                                "question one\nassistant answer\nquestion two"
                            }
                        );
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn failed_replies_use_exact_ids_for_continuation_accounting() {
        for text in [String::new(), "partial \u{fffd}".to_string()] {
            let worker = sglang_commit_worker("sglang_runtime_v1_generate", "cumulative").await;
            worker
                .materialize_grpc(
                    &grpc_credit(0),
                    uuid::Uuid::nil(),
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            let backend = worker
                .grpc_sessions
                .borrow()
                .peek("runtime-session")
                .expect("turn zero retains its gRPC backend")
                .state
                .1
                .clone();
            let response = backend
                .prepare_reply_capture(aiperf_core::model::exchange::credit::TurnResponse {
                    text,
                    assistant_message: None,
                    assistant_raw_messages: None,
                    output_token_ids: Some(vec![201, 202]),
                    client_completion_tokens: None,
                    completion_tokens: None,
                    terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Failed,
                })
                .await
                .unwrap();
            assert_eq!(
                response.response().client_completion_tokens,
                Some(2),
                "the exact ID length, not tokenized text, supplies capture accounting"
            );
            worker
                .record_completed_response(
                    &grpc_credit(0),
                    uuid::Uuid::nil(),
                    response.into_response(),
                    Some(Box::new(aiperf_core::endpoints::GrpcSequenceCommit {
                        assistant_turn: Some(aiperf_core::endpoints::models::Turn {
                            role: Some("assistant".into()),
                            raw_token_ids: Some(vec![201, 202]),
                            ..Default::default()
                        }),
                    })),
                )
                .await
                .unwrap();

            let (_turn, next) = worker
                .materialize_grpc(
                    &grpc_credit(1),
                    uuid::Uuid::from_u128(1),
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            let request = aiperf_core::grpc_protocols::sglang::GenerateRequest::decode(
                next.request().messages()[0].clone(),
            )
            .unwrap();
            assert_eq!(request.input_ids, vec![101, 102, 201, 202, 103]);
        }
    }

    #[tokio::test]
    async fn completed_token_native_replies_use_exact_ids_for_continuation_accounting() {
        let mut worker = sglang_commit_worker("sglang_runtime_v1_generate", "cumulative").await;
        worker.recipe.response_tokenizer =
            std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin());
        worker
            .materialize_grpc(
                &grpc_credit(0),
                uuid::Uuid::nil(),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        let backend = worker
            .grpc_sessions
            .borrow()
            .entries
            .get("runtime-session")
            .expect("turn zero retains its gRPC backend")
            .value
            .state
            .1
            .clone();
        let response = backend
            .prepare_reply_capture(aiperf_core::model::exchange::credit::TurnResponse {
                text: String::new(),
                assistant_message: None,
                assistant_raw_messages: Some(vec![serde_json::json!({
                    "role": "assistant",
                    "raw_token_ids": [201, 202],
                })]),
                output_token_ids: Some(vec![201, 202]),
                client_completion_tokens: None,
                completion_tokens: None,
                terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            })
            .await
            .unwrap();
        assert_eq!(
            response.response().client_completion_tokens,
            Some(2),
            "a completed token-native reply accounts its exact ID length"
        );
        // The text-replay arm: supplementary IDs do not replace the pooled
        // count of the exact replay text for a completed reply.
        let expected = {
            use aiperf_core::model::exchange::TextTokenizer;
            aiperf_core::tokenizers::TiktokenTokenizer::builtin()
                .count("captured assistant")
                .unwrap() as u64
        };
        let text_response = backend
            .prepare_reply_capture(aiperf_core::model::exchange::credit::TurnResponse {
                text: "captured assistant".into(),
                assistant_message: None,
                assistant_raw_messages: None,
                output_token_ids: Some(vec![201, 202]),
                client_completion_tokens: None,
                completion_tokens: None,
                terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            })
            .await
            .unwrap();
        assert_eq!(
            text_response.response().client_completion_tokens,
            Some(expected),
            "a completed text reply keeps the pooled exact-text count"
        );
    }

    #[tokio::test]
    async fn grpc_commit_capture_depends_on_content_not_terminal_success() {
        for (terminal, reply, expected_prompt) in [
            (
                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Failed,
                aiperf_core::endpoints::models::Turn {
                    role: Some("assistant".into()),
                    texts: vec![aiperf_core::endpoints::models::Media::new(vec![
                        "partial committed reply".into(),
                    ])],
                    ..Default::default()
                },
                "question one\npartial committed reply\nquestion two",
            ),
            (
                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled,
                aiperf_core::endpoints::models::Turn {
                    role: Some("assistant".into()),
                    texts: vec![aiperf_core::endpoints::models::Media::new(vec![
                        "partial committed reply".into(),
                    ])],
                    ..Default::default()
                },
                "question one\npartial committed reply\nquestion two",
            ),
        ] {
            let worker =
                sglang_commit_worker("sglang_runtime_v1_text_generate", "incremental").await;
            worker
                .materialize_grpc(
                    &grpc_credit(0),
                    uuid::Uuid::nil(),
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            let mut response = grpc_response("artifact-only");
            response.terminal = terminal;
            response.assistant_message =
                Some(json!({"role":"assistant","content":"artifact-only"}));
            worker
                .record_completed_response(
                    &grpc_credit(0),
                    uuid::Uuid::nil(),
                    response,
                    Some(Box::new(aiperf_core::endpoints::GrpcSequenceCommit {
                        assistant_turn: Some(reply),
                    })),
                )
                .await
                .unwrap();

            let (_, next) = worker
                .materialize_grpc(
                    &grpc_credit(1),
                    uuid::Uuid::from_u128(1),
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            let prompt = aiperf_core::grpc_protocols::sglang::TextGenerateRequest::decode(
                next.request().messages()[0].clone(),
            )
            .unwrap()
            .text;
            assert_eq!(prompt, expected_prompt, "{terminal:?}");
        }
    }

    async fn vllm_grpc_worker(
        turns: serde_json::Value,
        context_mode: ConversationContextMode,
        reset_turn: Option<usize>,
    ) -> WorkerMaterializer {
        let mut compose = ComposeConfig::new("test-model", RngRoot::new(Some(1)));
        compose.default_context_mode = context_mode;
        let dataset = LoaderRegistry::with_core_formats()
            .unwrap()
            .build_dataset(
                Some("multi_turn"),
                &LoadConfig::new(DatasetSource::Inline(json!([{
                    "session_id": "grpc-session",
                    "turns": turns,
                }]))),
                &compose,
                &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let dataset = if let Some(index) = reset_turn {
            let mut conversations = dataset.conversations().to_vec();
            conversations[0].turns[index].reset_context = true;
            let mut segments =
                aiperf_core::segment_store::LayeredSegmentBuilder::over(dataset.segments().clone())
                    .unwrap();
            let raw_messages = serde_json::to_string(&json!([
                {"role": "user", "content": "before reset"},
                {"role": "assistant", "content": "recorded assistant"},
            ]))
            .unwrap();
            conversations[0].turns[index].raw_messages =
                Some(segments.intern_raw(&raw_messages).unwrap());
            let segments = std::sync::Arc::new(segments.freeze().unwrap());
            crate::dataset::Dataset::new(
                conversations,
                segments,
                dataset.programs().clone(),
                "sequential",
                context_mode,
            )
            .unwrap()
        } else {
            dataset
        };
        let resolver = vllm_grpc_resolver();
        let resident = prepare_resident_dataset(
            dataset,
            resolver.as_ref(),
            "test-model",
            &DEFAULT_RESIDENT_DATASET_LOWERER,
        )
        .unwrap();
        // Build-time tokenization is intentional; every subsequent gRPC
        // first/continuation materialization must use the authored count only.
        WorkerMaterializationRecipe::from_resident_view(
            crate::dataset::ResidentDatasetView::full(resident),
            "test-model",
            std::sync::Arc::new(crate::dataset::EndpointRequestMaterializer),
            std::sync::Arc::new(aiperf_core::tokenizers::RequestPathTripwireTokenizer),
            4,
        )
        .build(vllm_grpc_resolver())
    }

    /// Exercise ordinary-cache lifecycle with the gRPC fixture's sampled state;
    /// HTTP payload formatting is covered through the public integration path.
    fn retain_ordinary_worker_session(
        worker: &WorkerMaterializer,
        credit: &aiperf_core::model::exchange::credit::CreditIdentity,
        request_id: uuid::Uuid,
    ) {
        let session = worker.session_for(credit, request_id).unwrap();
        retain_materialized(
            &worker.sessions,
            credit,
            request_id,
            session,
            &worker.recipe.view,
        )
        .unwrap();
    }

    #[derive(Debug)]
    struct PhaseObservedGrpcEndpoint {
        inner: Box<dyn aiperf_core::endpoints::PreparedEndpoint>,
        seen: std::sync::Arc<std::sync::atomic::AtomicU8>,
    }

    impl aiperf_core::endpoints::PreparedEndpoint for PhaseObservedGrpcEndpoint {
        fn config(&self) -> &aiperf_core::endpoints::EffectiveEndpointConfig {
            self.inner.config()
        }
        fn format_payload(
            &self,
            request: &aiperf_core::endpoints::PreparedRequest<'_>,
        ) -> aiperf_core::endpoints::models::EndpointResult<
            aiperf_core::segment_store::body_plan::BodyPlan,
        > {
            self.inner.format_payload(request)
        }
        fn precomputable_body(&self) -> bool {
            false
        }
        fn supports_grpc_operation(&self) -> bool {
            true
        }
        fn supports_grpc_streaming(&self, streaming: bool) -> bool {
            self.inner.supports_grpc_streaming(streaming)
        }
        fn renders_all_turns(&self) -> bool {
            self.inner.renders_all_turns()
        }
        fn headers(&self) -> &aiperf_core::model::exchange::headers::HeaderList {
            self.inner.headers()
        }
        fn readiness_policy(
            &self,
            model: &str,
        ) -> aiperf_core::endpoints::models::EndpointResult<aiperf_core::endpoints::ReadinessPolicy>
        {
            self.inner.readiness_policy(model)
        }
        fn parse_response(
            &self,
            response: &aiperf_core::model::exchange::endpoint_models::ServerResponse,
        ) -> aiperf_core::endpoints::models::EndpointResult<
            Option<aiperf_core::model::exchange::endpoint_models::ParsedResponse>,
        > {
            self.inner.parse_response(response)
        }
        fn extract_payload_inputs(
            &self,
            body: &serde_json::Value,
        ) -> aiperf_core::endpoints::models::ExtractedPayload {
            self.inner.extract_payload_inputs(body)
        }
        fn build_assistant_turn(
            &self,
            record: &aiperf_core::model::exchange::endpoint_models::RequestRecord,
        ) -> aiperf_core::endpoints::models::EndpointResult<
            Option<aiperf_core::endpoints::models::Turn>,
        > {
            self.inner.build_assistant_turn(record)
        }
        fn captures_assistant_turn(&self) -> bool {
            self.inner.captures_assistant_turn()
        }
        fn prepare_grpc_operation(
            &self,
            request: &aiperf_core::endpoints::PreparedRequest<'_>,
            body: &aiperf_core::segment_store::body_plan::BodyPlan,
            store: &dyn aiperf_core::segment_store::SegmentStore,
            overrides: &aiperf_core::model::exchange::endpoint::Overrides,
            request_id: uuid::Uuid,
            capture: RawCapturePolicy,
        ) -> aiperf_core::endpoints::models::EndpointResult<
            aiperf_core::endpoints::PreparedGrpcOperation,
        > {
            self.seen.store(
                match request.credit_phase() {
                    aiperf_core::model::exchange::credit::CreditPhase::Warmup => 1,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling => 2,
                },
                std::sync::atomic::Ordering::SeqCst,
            );
            self.inner
                .prepare_grpc_operation(request, body, store, overrides, request_id, capture)
        }
    }

    #[tokio::test]
    async fn retained_grpc_materialization_uses_each_active_phase_without_losing_replies() {
        use aiperf_core::model::exchange::credit::CreditPhase;
        for (first_phase, next_phase) in [
            (CreditPhase::Warmup, CreditPhase::Profiling),
            (CreditPhase::Profiling, CreditPhase::Warmup),
        ] {
            let base = vllm_grpc_worker(
                json!([
                    {"text":"first user","output_length":4},
                    {"text":"second user","output_length":4},
                ]),
                ConversationContextMode::DeltasWithoutResponses,
                None,
            )
            .await;
            let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
            let endpoint_id = aiperf_core::registry::EndpointId::new("vllm_grpc_generate").unwrap();
            let seen = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0));
            let inner = registry
                .prepare(
                    &endpoint_id,
                    aiperf_core::endpoints::RawEndpointConfig {
                        streaming: true,
                        ..Default::default()
                    },
                )
                .unwrap();
            let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
            let key = table
                .push(Box::new(PhaseObservedGrpcEndpoint {
                    inner,
                    seen: seen.clone(),
                })
                    as Box<dyn aiperf_core::endpoints::PreparedEndpoint>)
                .unwrap();
            let resolver = std::rc::Rc::new(
                PreparedEndpointTableResolver::single(
                    std::rc::Rc::new(table),
                    aiperf_core::model::exchange::credit::PreparedEndpointReference {
                        key,
                        endpoint_id,
                    },
                )
                .unwrap(),
            );
            let worker = base.recipe.clone().build(resolver);
            let first_id = uuid::Uuid::from_u128(41);
            let (first, operation) = worker
                .materialize_grpc(
                    &grpc_credit(0),
                    first_id,
                    RawCapturePolicy::Disabled,
                    first_phase,
                )
                .unwrap();
            let code = |phase| match phase {
                CreditPhase::Warmup => 1,
                CreditPhase::Profiling => 2,
            };
            assert_eq!(
                seen.swap(0, std::sync::atomic::Ordering::SeqCst),
                code(first_phase)
            );
            assert_eq!(first.uuid, first_id);
            assert_eq!(first.credit_phase, first_phase);
            assert_eq!(operation_prompt(&operation), "first user");
            worker
                .record_completed_response(
                    &grpc_credit(0),
                    first_id,
                    aiperf_core::model::exchange::credit::TurnResponse {
                        text: "captured assistant".into(),
                        assistant_message: None,
                        assistant_raw_messages: None,
                        output_token_ids: None,
                        completion_tokens: Some(2),
                        client_completion_tokens: Some(2),
                        terminal:
                            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                    },
                    None,
                )
                .await
                .unwrap();
            let next_id = uuid::Uuid::from_u128(42);
            let (next, operation) = worker
                .materialize_grpc(
                    &grpc_credit(1),
                    next_id,
                    RawCapturePolicy::Disabled,
                    next_phase,
                )
                .unwrap();
            assert_eq!(
                seen.load(std::sync::atomic::Ordering::SeqCst),
                code(next_phase)
            );
            assert_eq!(next.uuid, next_id);
            assert_eq!(next.credit_phase, next_phase);
            let prompt = operation_prompt(&operation);
            assert!(prompt.contains("first user"));
            assert!(prompt.contains("captured assistant"));
            assert!(prompt.contains("second user"));
            worker.close_session("runtime-session");
            assert!(worker.grpc_sessions.borrow().is_empty());
        }
    }

    fn grpc_credit(turn_index: usize) -> aiperf_core::model::exchange::credit::CreditIdentity {
        aiperf_core::model::exchange::credit::CreditIdentity {
            cache_bust: None,
            conversation_id: "grpc-session".into(),
            x_correlation_id: "runtime-session".into(),
            turn_index,
            num_turns: 2,
        }
    }

    fn operation_prompt(operation: &aiperf_core::endpoints::PreparedGrpcOperation) -> String {
        let request = GenerateRequest::decode(operation.request().messages()[0].clone()).unwrap();
        match request.prompt.unwrap() {
            generate_request::Prompt::Text(text) => text,
            generate_request::Prompt::TokenIds(_) => panic!("expected text prompt"),
        }
    }

    fn operation_token_ids(operation: &aiperf_core::endpoints::PreparedGrpcOperation) -> Vec<u32> {
        let request = GenerateRequest::decode(operation.request().messages()[0].clone()).unwrap();
        match request.prompt.unwrap() {
            generate_request::Prompt::Text(_) => panic!("expected token prompt"),
            generate_request::Prompt::TokenIds(ids) => ids.ids,
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn grpc_final_reply_skips_capture_and_tokenization() {
        let worker = vllm_grpc_worker(
            json!([
                {"text": "only user", "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        let mut credit = grpc_credit(0);
        credit.num_turns = 1;
        worker
            .materialize_grpc(
                &credit,
                uuid::Uuid::nil(),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        let mut response = grpc_response("unused final reply");
        response.completion_tokens = None;
        // The recipe's tripwire panics on any count, even on a pool thread.
        worker
            .record_completed_response(&credit, uuid::Uuid::nil(), response, None)
            .await
            .unwrap();
        assert!(worker.grpc_sessions.borrow().is_empty());
    }

    struct GatedReplyTokenizer {
        reactor: std::thread::ThreadId,
        started: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
    }

    impl aiperf_core::model::exchange::TextTokenizer for GatedReplyTokenizer {
        fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
            assert_ne!(std::thread::current().id(), self.reactor);
            self.started
                .lock()
                .unwrap()
                .take()
                .unwrap()
                .send(())
                .unwrap();
            self.release.lock().unwrap().recv().unwrap();
            aiperf_core::model::exchange::TextTokenizer::encode(
                &aiperf_core::tokenizers::ScalarOnlyTokenizer,
                text,
            )
        }

        fn decode(&self, ids: &[u32]) -> aiperf_core::model::exchange::TokenizerResult<String> {
            aiperf_core::model::exchange::TextTokenizer::decode(
                &aiperf_core::tokenizers::ScalarOnlyTokenizer,
                ids,
            )
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }
        fn eos_token_id(&self) -> Option<u32> {
            None
        }
        fn name(&self) -> &str {
            "gated-reply"
        }
        fn has_blocking_io(&self) -> bool {
            true
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn grpc_reply_capture_yields_and_ignores_retirement_or_replacement_during_count() {
        for replace in [false, true] {
            let mut worker = vllm_grpc_worker(
                json!([
                    {"text": "first user", "output_length": 4},
                    {"text": "second user", "output_length": 4},
                ]),
                ConversationContextMode::DeltasWithoutResponses,
                None,
            )
            .await;
            let (started, waiting) = tokio::sync::oneshot::channel();
            let (release, blocked) = std::sync::mpsc::channel();
            worker.recipe.response_tokenizer = std::sync::Arc::new(GatedReplyTokenizer {
                reactor: std::thread::current().id(),
                started: std::sync::Mutex::new(Some(started)),
                release: std::sync::Mutex::new(blocked),
            });
            let old = uuid::Uuid::from_u128(11);
            let new = uuid::Uuid::from_u128(12);
            worker
                .materialize_grpc(
                    &grpc_credit(0),
                    old,
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            let mut response = grpc_response("stale assistant");
            response.completion_tokens = None;
            // Exercise asynchronous text fallback, not exact-ID accounting.
            response.output_token_ids = None;
            let credit = grpc_credit(0);
            let capture = worker.record_completed_response(&credit, old, response, None);
            let retirement = async {
                waiting.await.unwrap();
                worker.close_session("runtime-session");
                if replace {
                    worker
                        .materialize_grpc(
                            &grpc_credit(0),
                            new,
                            RawCapturePolicy::Disabled,
                            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                        )
                        .unwrap();
                }
                release.send(()).unwrap();
            };
            let (result, ()) = tokio::join!(capture, retirement);
            result.unwrap();
            if replace {
                worker
                    .record_completed_response(
                        &grpc_credit(0),
                        new,
                        grpc_response("fresh assistant"),
                        None,
                    )
                    .await
                    .unwrap();
                let (_, next) = worker
                    .materialize_grpc(
                        &grpc_credit(1),
                        uuid::Uuid::from_u128(13),
                        RawCapturePolicy::Disabled,
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    )
                    .unwrap();
                assert_eq!(
                    operation_prompt(&next),
                    "first user\nfresh assistant\nsecond user"
                );
            } else {
                assert!(worker.grpc_sessions.borrow().is_empty());
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn grpc_reply_capture_reuses_counts_and_preserves_cumulative_context() {
        use aiperf_core::model::exchange::TextTokenizer;
        for text in ["captured assistant", "回答 with unicode", ""] {
            let expected = aiperf_core::tokenizers::TiktokenTokenizer::builtin()
                .count(text)
                .unwrap() as u64;
            let mut results = Vec::new();
            for mode in ["usage", "reuse", "pool"] {
                let mut worker = vllm_grpc_worker(
                    json!([
                        {"text": "first user", "output_length": 4},
                        {"text": "second user", "output_length": 4},
                    ]),
                    ConversationContextMode::DeltasWithoutResponses,
                    None,
                )
                .await;
                if mode == "pool" {
                    worker.recipe.response_tokenizer =
                        std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin());
                }
                worker
                    .materialize_grpc(
                        &grpc_credit(0),
                        uuid::Uuid::nil(),
                        RawCapturePolicy::Disabled,
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    )
                    .unwrap();
                worker
                    .record_completed_response(
                        &grpc_credit(0),
                        uuid::Uuid::nil(),
                        aiperf_core::model::exchange::credit::TurnResponse {
                            text: text.into(),
                            // An explicit text reply distinguishes empty text
                            // from native vLLM's absent-message token sentinel.
                            assistant_message: Some(json!({
                                "role": "assistant", "content": text,
                            })),
                            assistant_raw_messages: None,
                            // These modes compare text-count reuse and fallback;
                            // exact token-ID accounting has its own regression.
                            output_token_ids: None,
                            completion_tokens: (mode == "usage").then_some(expected),
                            client_completion_tokens: match mode {
                                "usage" => Some(expected + 7),
                                "reuse" => Some(expected),
                                _ => None,
                            },
                            terminal:
                                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                        },
                        None,
                    )
                    .await
                    .unwrap();
                let (turn, operation) = worker
                    .materialize_grpc(
                        &grpc_credit(1),
                        uuid::Uuid::from_u128(1),
                        RawCapturePolicy::Disabled,
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    )
                    .unwrap();
                results.push((turn.input_length, operation_prompt(&operation)));
            }
            assert_eq!(results[0], results[1], "reused count: {text:?}");
            assert_eq!(results[0], results[2], "pooled count: {text:?}");
        }
    }

    #[tokio::test]
    async fn non_successful_terminals_retain_only_produced_assistant_content() {
        for (terminal, text, expected_prompt) in [
            (
                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Failed,
                "partial assistant",
                "first user\npartial assistant\nsecond user",
            ),
            (
                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled,
                "",
                "first user\nsecond user",
            ),
        ] {
            let mut worker = vllm_grpc_worker(
                json!([
                    {"text": "first user", "output_length": 4},
                    {"text": "second user", "output_length": 4},
                ]),
                ConversationContextMode::DeltasWithoutResponses,
                None,
            )
            .await;
            worker.recipe.response_tokenizer =
                std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin());
            worker
                .materialize_grpc(
                    &grpc_credit(0),
                    uuid::Uuid::nil(),
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            worker
                .record_completed_response(
                    &grpc_credit(0),
                    uuid::Uuid::nil(),
                    aiperf_core::model::exchange::credit::TurnResponse {
                        text: text.into(),
                        assistant_message: None,
                        assistant_raw_messages: None,
                        output_token_ids: None,
                        client_completion_tokens: None,
                        completion_tokens: None,
                        terminal,
                    },
                    None,
                )
                .await
                .unwrap();

            let (_, next) = worker
                .materialize_grpc(
                    &grpc_credit(1),
                    uuid::Uuid::from_u128(1),
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            assert_eq!(operation_prompt(&next), expected_prompt, "{terminal:?}");
        }
    }

    #[tokio::test]
    async fn grpc_multiturn_materialization_replays_captured_assistant_text_sequentially() {
        // This fails if gRPC materialization jump-resumes turn 1 instead of advancing the
        // worker-owned session after its real turn-0 response was captured.
        let worker = vllm_grpc_worker(
            json!([
                {"text": "first user", "output_length": 4},
                {"text": "second user", "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        let (_, first_operation) = worker
            .materialize_grpc(
                &grpc_credit(0),
                uuid::Uuid::nil(),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(operation_prompt(&first_operation), "first user");

        worker
            .record_completed_response(
                &grpc_credit(0),
                uuid::Uuid::nil(),
                aiperf_core::model::exchange::credit::TurnResponse {
                    text: "captured assistant".into(),
                    assistant_message: None,
                    assistant_raw_messages: None,
                    output_token_ids: Some(vec![101, 102]),
                    client_completion_tokens: None,
                    completion_tokens: Some(2),
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                },
                None,
            )
            .await
            .unwrap();
        let (_, second_operation) = worker
            .materialize_grpc(
                &grpc_credit(1),
                uuid::Uuid::from_u128(1),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();

        assert_eq!(
            operation_prompt(&second_operation),
            "first user\ncaptured assistant\nsecond user"
        );
    }

    /// An incomplete chain retains a real worker-local cursor and response.
    /// Explicit terminal cleanup must let that same materializer replay the
    /// same fixed identity without the prior cursor or assistant history.
    /// This pins the cleanup seam, not CLI phase-teardown delivery of cleanup.
    #[tokio::test]
    async fn grpc_worker_reuses_fixed_identity_after_discarding_an_incomplete_session() {
        let worker = vllm_grpc_worker(
            json!([
                {"text": "first user", "output_length": 4},
                {"text": "second user", "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        let response = |text: &str| aiperf_core::model::exchange::credit::TurnResponse {
            text: text.into(),
            assistant_message: None,
            assistant_raw_messages: None,
            output_token_ids: Some(vec![101, 102]),
            client_completion_tokens: None,
            completion_tokens: Some(2),
            terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
        };
        let (_, incomplete_first) = worker
            .materialize_grpc(
                &grpc_credit(0),
                uuid::Uuid::from_u128(101),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        worker
            .record_completed_response(
                &grpc_credit(0),
                uuid::Uuid::from_u128(101),
                response("stale assistant"),
                None,
            )
            .await
            .unwrap();
        assert_eq!(worker.grpc_sessions.borrow().len(), 1);
        assert!(
            worker
                .grpc_sessions
                .borrow()
                .contains_key("runtime-session")
        );

        // The continuation never ran. Deliver the terminal cleanup explicitly,
        // then reuse the identical correlation on the identical materializer.
        worker.discard_session(&grpc_credit(0), uuid::Uuid::from_u128(101));
        assert!(worker.grpc_sessions.borrow().is_empty());
        let (_, replay_first) = worker
            .materialize_grpc(
                &grpc_credit(0),
                uuid::Uuid::from_u128(102),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(operation_prompt(&incomplete_first), "first user");
        assert_eq!(operation_prompt(&replay_first), "first user");
        let mut incomplete =
            GenerateRequest::decode(incomplete_first.request().messages()[0].clone()).unwrap();
        let mut replay =
            GenerateRequest::decode(replay_first.request().messages()[0].clone()).unwrap();
        assert_eq!(
            incomplete.request_id,
            uuid::Uuid::from_u128(101).to_string()
        );
        assert_eq!(replay.request_id, uuid::Uuid::from_u128(102).to_string());
        incomplete.request_id.clear();
        replay.request_id.clear();
        assert_eq!(replay, incomplete, "only the fresh request id differs");
        worker
            .record_completed_response(
                &grpc_credit(0),
                uuid::Uuid::from_u128(102),
                response("fresh assistant"),
                None,
            )
            .await
            .unwrap();
        let (_, replay_second) = worker
            .materialize_grpc(
                &grpc_credit(1),
                uuid::Uuid::from_u128(103),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(
            operation_prompt(&replay_second),
            "first user\nfresh assistant\nsecond user",
            "the replay must contain only its own assistant history"
        );
        worker
            .record_completed_response(
                &grpc_credit(1),
                uuid::Uuid::from_u128(103),
                response("final assistant"),
                None,
            )
            .await
            .unwrap();
        assert!(worker.grpc_sessions.borrow().is_empty());
    }

    /// Session close is keyed by runtime session id, idempotent for unknown,
    /// repeated, and already-completed sessions, and leaves every other
    /// session's cursor and history intact.
    #[tokio::test]
    async fn grpc_worker_close_session_is_idempotent_and_isolated() {
        let worker = vllm_grpc_worker(
            json!([
                {"text": "first user", "output_length": 4},
                {"text": "second user", "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        let credit =
            |session: &str, turn_index| aiperf_core::model::exchange::credit::CreditIdentity {
                x_correlation_id: session.into(),
                ..grpc_credit(turn_index)
            };
        let response = |text: &str| aiperf_core::model::exchange::credit::TurnResponse {
            text: text.into(),
            assistant_message: None,
            assistant_raw_messages: None,
            output_token_ids: Some(vec![101, 102]),
            client_completion_tokens: None,
            completion_tokens: Some(2),
            terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
        };

        // A never-started session closes as a no-op.
        worker.close_session("never-started");
        assert!(worker.grpc_sessions.borrow().is_empty());

        for (session, text) in [
            ("closed", "closed assistant"),
            ("survivor", "survivor assistant"),
        ] {
            worker
                .materialize_grpc(
                    &credit(session, 0),
                    uuid::Uuid::nil(),
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            worker
                .record_completed_response(
                    &credit(session, 0),
                    uuid::Uuid::nil(),
                    response(text),
                    None,
                )
                .await
                .unwrap();
        }
        assert_eq!(worker.grpc_sessions.borrow().len(), 2);

        worker.close_session("closed");
        worker.close_session("closed");
        let retained: Vec<_> = worker.grpc_sessions.borrow().keys().cloned().collect();
        assert_eq!(retained, ["survivor"]);

        // The survivor continues with its own history only.
        let (_, survivor_second) = worker
            .materialize_grpc(
                &credit("survivor", 1),
                uuid::Uuid::from_u128(1),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(
            operation_prompt(&survivor_second),
            "first user\nsurvivor assistant\nsecond user"
        );
        worker
            .record_completed_response(
                &credit("survivor", 1),
                uuid::Uuid::from_u128(1),
                response("final assistant"),
                None,
            )
            .await
            .unwrap();
        assert!(worker.grpc_sessions.borrow().is_empty());
        // Closing an already-completed session is a no-op.
        worker.close_session("survivor");
        assert!(worker.grpc_sessions.borrow().is_empty());

        // The closed id restarts at turn 0 with no stale cursor or history.
        let (_, replay_first) = worker
            .materialize_grpc(
                &credit("closed", 0),
                uuid::Uuid::nil(),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(operation_prompt(&replay_first), "first user");
    }

    fn grpc_response(text: &str) -> aiperf_core::model::exchange::credit::TurnResponse {
        aiperf_core::model::exchange::credit::TurnResponse {
            text: text.into(),
            assistant_message: None,
            assistant_raw_messages: None,
            output_token_ids: Some(vec![101, 102]),
            client_completion_tokens: None,
            completion_tokens: Some(2),
            terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
        }
    }

    /// Without any close, a same-ID turn 0 (the next phase replaying a
    /// duration-truncated fixed-schedule chain) replaces the abandoned entry
    /// instead of failing `advance_to(0)` on its stale cursor.
    #[tokio::test]
    async fn grpc_worker_turn_zero_replaces_an_abandoned_incomplete_session() {
        let worker = vllm_grpc_worker(
            json!([
                {"text": "first user", "output_length": 4},
                {"text": "second user", "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        let abandoned = uuid::Uuid::from_u128(1);
        worker
            .materialize_grpc(
                &grpc_credit(0),
                abandoned,
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        worker
            .record_completed_response(
                &grpc_credit(0),
                abandoned,
                grpc_response("stale assistant"),
                None,
            )
            .await
            .unwrap();
        assert_eq!(worker.grpc_sessions.borrow().len(), 1);

        let replay = uuid::Uuid::from_u128(10);
        let (_, first) = worker
            .materialize_grpc(
                &grpc_credit(0),
                replay,
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap_or_else(|error| panic!("turn 0 must replace the abandoned session: {error:#}"));
        assert_eq!(operation_prompt(&first), "first user");
        worker
            .record_completed_response(
                &grpc_credit(0),
                replay,
                grpc_response("fresh assistant"),
                None,
            )
            .await
            .unwrap();
        let (_, second) = worker
            .materialize_grpc(
                &grpc_credit(1),
                uuid::Uuid::from_u128(11),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(
            operation_prompt(&second),
            "first user\nfresh assistant\nsecond user",
            "the replacement must carry only its own history"
        );
        assert_eq!(worker.recovered_sessions.get(), 1);
        worker
            .materialize_grpc(
                &grpc_credit(0),
                uuid::Uuid::from_u128(12),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(worker.recovered_sessions.get(), 2);
    }

    /// Completion and failure callbacks of a closed session's in-flight turn
    /// arrive late (gRPC keeps a cancelled dispatch alive through cleanup);
    /// they must neither splice into nor release a same-ID successor.
    #[tokio::test]
    async fn grpc_worker_ignores_late_callbacks_from_a_replaced_generation() {
        assert_late_callbacks_leave_successor_untouched(true).await;
    }

    #[tokio::test]
    async fn grpc_worker_self_heal_ignores_replaced_generations_late_callbacks() {
        assert_late_callbacks_leave_successor_untouched(false).await;
    }

    async fn assert_late_callbacks_leave_successor_untouched(explicit_close: bool) {
        let worker = vllm_grpc_worker(
            json!([
                {"text": "first user", "output_length": 4},
                {"text": "second user", "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        let closed = uuid::Uuid::from_u128(1);
        worker
            .materialize_grpc(
                &grpc_credit(0),
                closed,
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        if explicit_close {
            worker.close_session("runtime-session");
        }
        let successor = uuid::Uuid::from_u128(10);
        worker
            .materialize_grpc(
                &grpc_credit(0),
                successor,
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();

        // Late completion, late final-turn completion, and late failure of
        // the closed generation are all ignored.
        worker
            .record_completed_response(
                &grpc_credit(0),
                closed,
                grpc_response("stale assistant"),
                None,
            )
            .await
            .unwrap();
        worker
            .record_completed_response(&grpc_credit(1), closed, grpc_response("stale final"), None)
            .await
            .unwrap();
        worker.discard_session(&grpc_credit(0), closed);
        assert_eq!(worker.grpc_sessions.borrow().len(), 1);

        worker
            .record_completed_response(
                &grpc_credit(0),
                successor,
                grpc_response("fresh assistant"),
                None,
            )
            .await
            .unwrap();
        let next = uuid::Uuid::from_u128(11);
        let (_, second) = worker
            .materialize_grpc(
                &grpc_credit(1),
                next,
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(
            operation_prompt(&second),
            "first user\nfresh assistant\nsecond user"
        );
        // The successor's own final completion releases it.
        worker
            .record_completed_response(
                &grpc_credit(1),
                next,
                grpc_response("final assistant"),
                None,
            )
            .await
            .unwrap();
        assert!(worker.grpc_sessions.borrow().is_empty());
    }

    #[tokio::test]
    async fn worker_close_session_clears_non_grpc_retained_sessions_only_for_its_id() {
        let worker = vllm_grpc_worker(
            json!([
                {"text": "first user", "output_length": 4},
                {"text": "second user", "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        let first = grpc_credit(0);
        let mut survivor = first.clone();
        survivor.x_correlation_id = "survivor".into();
        // Exercise the ordinary sessions map, not grpc_session_for's map.
        retain_ordinary_worker_session(&worker, &first, uuid::Uuid::from_u128(1));
        retain_ordinary_worker_session(&worker, &survivor, uuid::Uuid::from_u128(2));
        assert_eq!(worker.sessions.borrow().len(), 2);
        assert!(worker.grpc_sessions.borrow().is_empty());
        worker.close_session(&first.x_correlation_id);
        worker.close_session(&first.x_correlation_id);
        worker.close_session("absent");
        assert_eq!(worker.sessions.borrow().len(), 1);
        assert!(worker.sessions.borrow().contains_key("survivor"));
        retain_ordinary_worker_session(&worker, &first, uuid::Uuid::from_u128(3));
        assert_eq!(worker.sessions.borrow().len(), 2);
    }

    #[tokio::test]
    async fn grpc_multiturn_materialization_normalizes_native_vllm_assistant_history() {
        // This fails if native vLLM's captured assistant JSON is retained as a
        // raw message: text continuations require canonical text turns.
        let worker = vllm_grpc_worker(
            json!([
                {"text": "first user", "output_length": 4},
                {"text": "second user", "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        let (_, first_operation) = worker
            .materialize_grpc(
                &grpc_credit(0),
                uuid::Uuid::nil(),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(operation_prompt(&first_operation), "first user");

        worker
            .record_completed_response(
                &grpc_credit(0),
                uuid::Uuid::nil(),
                aiperf_core::model::exchange::credit::TurnResponse {
                    text: "captured assistant".into(),
                    // This is the native vLLM gRPC capture shape emitted at runtime.
                    assistant_message: Some(json!({
                        "role": "assistant",
                        "content": "captured assistant",
                    })),
                    assistant_raw_messages: None,
                    output_token_ids: Some(vec![101, 102]),
                    client_completion_tokens: None,
                    completion_tokens: Some(2),
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                },
                None,
            )
            .await
            .unwrap();
        let (_, second_operation) = worker
            .materialize_grpc(
                &grpc_credit(1),
                uuid::Uuid::from_u128(1),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();

        assert_eq!(
            operation_prompt(&second_operation),
            "first user\ncaptured assistant\nsecond user"
        );

        let token_worker = vllm_grpc_worker(
            json!([
                {"raw_token_ids": [11, 12], "output_length": 4},
                {"raw_token_ids": [13], "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        token_worker
            .materialize_grpc(
                &grpc_credit(0),
                uuid::Uuid::from_u128(202),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        token_worker
            .record_completed_response(
                &grpc_credit(0),
                uuid::Uuid::from_u128(202),
                aiperf_core::model::exchange::credit::TurnResponse {
                    text: "captured assistant".into(),
                    assistant_message: Some(json!({
                        "role": "assistant",
                        "content": "captured assistant",
                    })),
                    assistant_raw_messages: None,
                    output_token_ids: Some(vec![101, 102]),
                    client_completion_tokens: None,
                    completion_tokens: Some(2),
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                },
                None,
            )
            .await
            .unwrap();
        let (_, token_operation) = token_worker
            .materialize_grpc(
                &grpc_credit(1),
                uuid::Uuid::from_u128(203),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();

        assert_eq!(
            operation_token_ids(&token_operation),
            vec![11, 12, 101, 102, 13]
        );
    }

    #[tokio::test]
    async fn grpc_multiturn_materialization_rejects_non_mirror_vllm_assistant_history() {
        // This fails if vLLM capture normalizes every assistant JSON value
        // instead of only the native runtime's synthesized text mirror.
        let worker = vllm_grpc_worker(
            json!([
                {"text": "first user", "output_length": 4},
                {"text": "second user", "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        worker
            .materialize_grpc(
                &grpc_credit(0),
                uuid::Uuid::nil(),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        worker
            .record_completed_response(
                &grpc_credit(0),
                uuid::Uuid::nil(),
                aiperf_core::model::exchange::credit::TurnResponse {
                    text: "captured assistant".into(),
                    assistant_message: Some(json!({
                        "role": "assistant",
                        "content": "mismatched assistant mirror",
                    })),
                    assistant_raw_messages: None,
                    output_token_ids: Some(vec![101, 102]),
                    client_completion_tokens: None,
                    completion_tokens: Some(2),
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                },
                None,
            )
            .await
            .unwrap();

        let error = worker
            .materialize_grpc(
                &grpc_credit(1),
                uuid::Uuid::from_u128(1),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("exactly one canonical text part"));
    }

    #[tokio::test]
    async fn grpc_multiturn_materialization_replays_captured_assistant_tokens_sequentially() {
        // This fails if the native gRPC continuation does not advance the retained worker
        // session and therefore loses the stream's captured token IDs.
        let worker = vllm_grpc_worker(
            json!([
                {"raw_token_ids": [11, 12], "output_length": 4},
                {"raw_token_ids": [13], "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        let (_, first_operation) = worker
            .materialize_grpc(
                &grpc_credit(0),
                uuid::Uuid::nil(),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(operation_token_ids(&first_operation), vec![11, 12]);

        worker
            .record_completed_response(
                &grpc_credit(0),
                uuid::Uuid::nil(),
                aiperf_core::model::exchange::credit::TurnResponse {
                    text: "captured assistant".into(),
                    assistant_message: None,
                    assistant_raw_messages: None,
                    output_token_ids: Some(vec![101, 102]),
                    client_completion_tokens: None,
                    completion_tokens: Some(2),
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                },
                None,
            )
            .await
            .unwrap();
        let (_, second_operation) = worker
            .materialize_grpc(
                &grpc_credit(1),
                uuid::Uuid::from_u128(1),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();

        assert_eq!(
            operation_token_ids(&second_operation),
            vec![11, 12, 101, 102, 13]
        );
    }

    #[tokio::test]
    async fn grpc_vllm_id_only_sequence_remains_replayable_by_text_requests() {
        use aiperf_core::grpc_protocols::vllm::{
            FinishInfo, GenerateResponse, SequenceOutput, finish_info,
        };
        use aiperf_core::grpc_protocols::{GrpcResponseFrame, GrpcStatusFacts, GrpcTransportEnd};

        for capture in [RawCapturePolicy::Disabled, RawCapturePolicy::Enabled] {
            let worker = vllm_grpc_worker(
                json!([
                    {"text":"first user","output_length":4},
                    {"text":"second user","output_length":4},
                ]),
                ConversationContextMode::DeltasWithoutResponses,
                None,
            )
            .await;
            let (_, operation) = worker
                .materialize_grpc(
                    &grpc_credit(0),
                    uuid::Uuid::nil(),
                    capture,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            let (_, _, _, mut sequence) = operation.into_parts();
            let frame = GenerateResponse {
                outputs: Some(SequenceOutput {
                    index: 0,
                    text: String::new(),
                    token_ids: vec![41],
                    num_tokens: 1,
                    finish_info: Some(FinishInfo {
                        num_output_tokens: 1,
                        finish_reason: finish_info::FinishReason::Stop as i32,
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            };
            sequence
                .decode(&GrpcResponseFrame::new(
                    1,
                    bytes::Bytes::from(frame.encode_to_vec()),
                ))
                .unwrap();
            let commit = sequence
                .finish(GrpcTransportEnd {
                    status: GrpcStatusFacts {
                        code: 0,
                        message: String::new(),
                        details: bytes::Bytes::new(),
                        http_status: 200,
                    },
                    response_metadata: Default::default(),
                    trailers: Default::default(),
                })
                .unwrap();
            let assistant = commit.assistant_turn.as_ref().unwrap();
            assert_eq!(assistant.raw_token_ids, Some(vec![41]));
            assert_eq!(assistant.texts[0].contents, [""]);
            let mut response = grpc_response("");
            response.completion_tokens = Some(1);
            worker
                .record_completed_response(
                    &grpc_credit(0),
                    uuid::Uuid::nil(),
                    response,
                    Some(Box::new(commit)),
                )
                .await
                .unwrap();
            let (_, second) = worker
                .materialize_grpc(
                    &grpc_credit(1),
                    uuid::Uuid::from_u128(1),
                    capture,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            assert_eq!(operation_prompt(&second), "first user\n\nsecond user");
        }
    }

    #[tokio::test]
    async fn grpc_vllm_typed_commit_preserves_token_context_including_empty_eos() {
        for empty in [false, true] {
            for capture in [RawCapturePolicy::Disabled, RawCapturePolicy::Enabled] {
                let worker = vllm_grpc_worker(
                    json!([
                        {"raw_token_ids":[11,12],"output_length":4},
                        {"raw_token_ids":[13],"output_length":4},
                    ]),
                    ConversationContextMode::DeltasWithoutResponses,
                    None,
                )
                .await;
                worker
                    .materialize_grpc(
                        &grpc_credit(0),
                        uuid::Uuid::nil(),
                        capture,
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    )
                    .unwrap();
                let ids = if empty { vec![] } else { vec![101, 102] };
                let mut response = grpc_response("artifact-only");
                response.assistant_message =
                    Some(json!({"role":"assistant","content":"artifact-only"}));
                response.completion_tokens = Some(ids.len() as u64);
                worker
                    .record_completed_response(
                        &grpc_credit(0),
                        uuid::Uuid::nil(),
                        response,
                        Some(Box::new(aiperf_core::endpoints::GrpcSequenceCommit {
                            assistant_turn: Some(aiperf_core::endpoints::models::Turn {
                                role: Some("assistant".into()),
                                raw_token_ids: Some(ids.clone()),
                                ..Default::default()
                            }),
                        })),
                    )
                    .await
                    .unwrap();
                let (_, operation) = worker
                    .materialize_grpc(
                        &grpc_credit(1),
                        uuid::Uuid::from_u128(1),
                        capture,
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    )
                    .unwrap();
                let mut expected = vec![11, 12];
                expected.extend(ids);
                expected.push(13);
                assert_eq!(operation_token_ids(&operation), expected);
            }
        }
    }

    #[tokio::test]
    async fn grpc_multiturn_materialization_keeps_token_context_after_empty_native_reply() {
        // This fails if an immediate successful EOS loses the empty token-ID
        // vector and makes the next token-native protobuf request reject its
        // captured assistant history.
        let worker = vllm_grpc_worker(
            json!([
                {"raw_token_ids": [11, 12], "output_length": 4},
                {"raw_token_ids": [13], "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        let (_, first_operation) = worker
            .materialize_grpc(
                &grpc_credit(0),
                uuid::Uuid::nil(),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(operation_token_ids(&first_operation), vec![11, 12]);

        worker
            .record_completed_response(
                &grpc_credit(0),
                uuid::Uuid::nil(),
                aiperf_core::model::exchange::credit::TurnResponse {
                    text: String::new(),
                    assistant_message: None,
                    assistant_raw_messages: None,
                    // Runtime reduction intentionally omits empty values from
                    // public token metrics; the native endpoint identity and
                    // terminal zero count still prove this was an empty token
                    // reply rather than untyped assistant content.
                    output_token_ids: None,
                    client_completion_tokens: None,
                    completion_tokens: Some(0),
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                },
                None,
            )
            .await
            .unwrap();
        let (_, second_operation) = worker
            .materialize_grpc(
                &grpc_credit(1),
                uuid::Uuid::from_u128(1),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();

        assert_eq!(operation_token_ids(&second_operation), vec![11, 12, 13]);
    }

    #[tokio::test]
    async fn grpc_multiturn_materialization_rejects_nonzero_first_turn_without_history() {
        // This fails if the worker accepts a non-zero first credit and fabricates or replays
        // context that was never captured by this worker-owned session.
        let worker = vllm_grpc_worker(
            json!([
                {"text": "first user", "output_length": 4},
                {"text": "second user", "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;

        let error = worker
            .materialize_grpc(
                &grpc_credit(1),
                uuid::Uuid::nil(),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("live captured replies"),
            "missing captured history must fail closed: {error}"
        );

        let (_, first_operation) = worker
            .materialize_grpc(
                &grpc_credit(0),
                uuid::Uuid::nil(),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(
            operation_prompt(&first_operation),
            "first user",
            "failed turn 1 must not fabricate retained assistant history"
        );
    }

    /// Regression at the native source used by the hosted preparation path.
    /// The public prepare/RunOverrides regression is covered by the embedding tests.
    #[tokio::test]
    async fn same_document_seed_seven_repeats_request_and_session_ids() {
        let mut sequences = Vec::new();
        for _ in 0..2 {
            let root = RngRoot::new(Some(7));
            let dataset = LoaderRegistry::with_core_formats()
                .unwrap()
                .build_dataset(
                    Some("single_turn"),
                    &LoadConfig::new(DatasetSource::Inline(json!([
                        {"session_id":"c0","text":"hello world","output_length":4},
                    ]))),
                    &ComposeConfig::new("test-model", root),
                    &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
                )
                .await
                .unwrap();
            let resolver = chat_resolver();
            let resident = prepare_resident_dataset(
                dataset,
                resolver.as_ref(),
                "test-model",
                &DEFAULT_RESIDENT_DATASET_LOWERER,
            )
            .unwrap();
            let mut source = NativeDatasetConversationSource::preferred_with_prepared_resolver(
                crate::dataset::ResidentDatasetView::full(resident),
                "test-model",
                4,
                root,
                &crate::dataset::SamplerRegistry::with_builtin_strategies().unwrap(),
                resolver,
            )
            .unwrap();
            let sequence: Vec<_> = (0..3)
                .map(|_| {
                    let session = source.next(None).unwrap();
                    let turn = session.build_first_turn(None, Default::default()).unwrap();
                    (turn.uuid, turn.x_correlation_id)
                })
                .collect();
            sequences.push(sequence);
        }
        assert_eq!(sequences[0], sequences[1]);
    }

    struct CountingLowerer(Cell<usize>);

    impl ResidentDatasetLowerer for CountingLowerer {
        fn lower(
            &self,
            dataset: &mut crate::dataset::Dataset,
            endpoint_resolver: &dyn PreparedTurnEndpointResolver,
            primary_model_name: &str,
            timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
            has_warmup_phase: bool,
        ) -> anyhow::Result<()> {
            self.0.set(self.0.get() + 1);
            DEFAULT_RESIDENT_DATASET_LOWERER.lower(
                dataset,
                endpoint_resolver,
                primary_model_name,
                timing,
                has_warmup_phase,
            )
        }
    }

    #[test]
    fn cache_bust_export_fields_follow_phase_policy() {
        use aiperf_core::model::exchange::cache_bust::{CacheBustMarker, CacheBustTarget};
        use aiperf_core::model::exchange::credit::CreditPhase;

        let warmup_only = CacheBustMarker {
            target: CacheBustTarget::WarmupIsolationFirstTurn,
            text: "[warmup]\n\n".into(),
        };
        assert_eq!(
            NativeSessionBackend::cache_bust_export_fields(Some(&warmup_only), CreditPhase::Warmup,),
            (
                Some("[warmup]\n\n".into()),
                Some("warmup_isolation_first_turn".into()),
            )
        );
        assert_eq!(
            NativeSessionBackend::cache_bust_export_fields(
                Some(&warmup_only),
                CreditPhase::Profiling,
            ),
            (None, None)
        );

        let rid = CacheBustMarker {
            target: CacheBustTarget::SystemSuffix,
            text: "[rid:012345abcdef]".into(),
        };
        assert_eq!(
            NativeSessionBackend::cache_bust_export_fields(Some(&rid), CreditPhase::Profiling),
            (
                Some("[rid:012345abcdef]".into()),
                Some("system_suffix".into()),
            )
        );
        let disabled = CacheBustMarker {
            target: CacheBustTarget::None,
            text: String::new().into(),
        };
        assert_eq!(
            NativeSessionBackend::cache_bust_export_fields(Some(&disabled), CreditPhase::Warmup,),
            (None, None)
        );
        assert_eq!(
            NativeSessionBackend::cache_bust_export_fields(None, CreditPhase::Warmup),
            (None, None)
        );
    }

    #[tokio::test]
    async fn scheduled_source_mints_only_new_draws_across_phase_handles() {
        use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
        use aiperf_core::model::exchange::cache_bust::build_cache_bust_marker;
        use aiperf_core::model::exchange::credit::CreditPhase;

        let dataset = LoaderRegistry::with_core_formats()
            .unwrap()
            .build_dataset(
                Some("single_turn"),
                &LoadConfig::new(DatasetSource::Inline(json!([
                    {"session_id":"c0","text":"hello world","output_length":4},
                ]))),
                &ComposeConfig::new("test-model", RngRoot::new(Some(1))),
                &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let resolver = chat_resolver();
        let resident = prepare_resident_dataset(
            dataset,
            resolver.as_ref(),
            "test-model",
            &DEFAULT_RESIDENT_DATASET_LOWERER,
        )
        .unwrap();
        let view = crate::dataset::ResidentDatasetView::full(resident);
        let markers = cache_bust::RunScopedMarkers::new(
            "cache-probe".into(),
            CacheBustTarget::SystemPrefix,
            None,
        );
        for (ordinal, phase, deferred) in [
            (0, CreditPhase::Warmup, false),
            (1, CreditPhase::Profiling, true),
        ] {
            let mut source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
                view.clone(),
                "test-model",
                4,
                resolver.clone(),
            )
            .unwrap()
            .with_cache_bust_markers(markers.clone())
            .with_deferred_turn_bodies(deferred);
            assert!(source.build_input_payloads().unwrap().is_some());
            let reconstructed = source.session_for("c0", "reconstructed".into()).unwrap();
            assert!(
                reconstructed
                    .build_deferred_turn(
                        0,
                        None,
                        aiperf_core::dispatch::turn::TurnBuildOptions {
                            phase,
                            ..Default::default()
                        }
                    )
                    .unwrap()
                    .cache_bust
                    .is_none()
            );
            let session = source.next(None).unwrap();
            let mut turn = if deferred {
                session
                    .build_deferred_turn(
                        0,
                        None,
                        aiperf_core::dispatch::turn::TurnBuildOptions {
                            phase,
                            ..Default::default()
                        },
                    )
                    .unwrap()
            } else {
                session
                    .build_first_turn(
                        None,
                        aiperf_core::dispatch::turn::TurnBuildOptions {
                            phase,
                            ..Default::default()
                        },
                    )
                    .unwrap()
            };
            if !deferred {
                // Reformat must replace prepared facts with the new body's
                // facts rather than preserving an earlier parked snapshot.
                assert_eq!(turn.num_choices, Some(1));
                turn.num_choices = Some(97);
                session
                    .backend
                    .reformat_current_turn(
                        &mut turn,
                        TurnBuildOptions {
                            phase: CreditPhase::Profiling,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                assert_eq!(turn.num_choices, Some(1));
            }
            let expected = build_cache_bust_marker(
                "cache-probe",
                ordinal,
                ordinal,
                "c0",
                CacheBustTarget::SystemPrefix,
            )
            .unwrap();
            assert_eq!(turn.cache_bust_marker.as_deref(), Some(expected.as_str()));
            assert_eq!(turn.cache_bust_target.as_deref(), Some("system_prefix"));
            assert_eq!(turn.cache_bust.unwrap().text.as_ref(), expected.as_str());
        }
    }

    #[tokio::test]
    async fn scheduled_root_marker_is_retained_across_phases_until_retirement() {
        let dataset = LoaderRegistry::with_core_formats()
            .unwrap()
            .build_dataset(
                Some("single_turn"),
                &LoadConfig::new(DatasetSource::Inline(json!([
                    {"session_id":"c0","text":"hello world","output_length":4},
                ]))),
                &ComposeConfig::new("test-model", RngRoot::new(Some(1))),
                &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let resolver = chat_resolver();
        let resident = prepare_resident_dataset(
            dataset,
            resolver.as_ref(),
            "test-model",
            &DEFAULT_RESIDENT_DATASET_LOWERER,
        )
        .unwrap();
        let markers = cache_bust::RunScopedMarkers::new(
            "cache-probe".into(),
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix,
            None,
        );
        let make_source = || {
            NativeDatasetConversationSource::sequential_with_prepared_resolver(
                crate::dataset::ResidentDatasetView::full(resident.clone()),
                "test-model",
                4,
                resolver.clone(),
            )
            .unwrap()
            .with_cache_bust_markers(markers.clone())
        };
        let marker_for_root = |source: &NativeDatasetConversationSource| {
            source
                .root_session_for("c0", "fixed-schedule-c0".into())
                .unwrap()
                .build_deferred_turn(
                    0,
                    None,
                    aiperf_core::dispatch::turn::TurnBuildOptions {
                        phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                        ..Default::default()
                    },
                )
                .unwrap()
                .cache_bust
                .unwrap()
        };
        let warmup = make_source();
        assert!(
            warmup
                .root_session_for("missing", "invalid".into())
                .is_err()
        );
        let first = marker_for_root(&warmup);
        assert_eq!(first.text.as_ref(), "[rid:3af359325ea9]\n\n");
        let profiling = make_source();
        assert_eq!(marker_for_root(&profiling), first);
        profiling.release_marker("fixed-schedule-c0");
        assert_ne!(marker_for_root(&profiling), first);
    }

    #[tokio::test]
    async fn worker_materialization_retains_the_issued_marker_identity() {
        let dataset = LoaderRegistry::with_core_formats()
            .unwrap()
            .build_dataset(
                Some("multi_turn"),
                &LoadConfig::new(DatasetSource::Inline(json!([
                    {"session_id":"solo","turns":[
                        {"text":"hello world","output_length":4},
                        {"text":"followup","output_length":4}
                    ]},
                ]))),
                &ComposeConfig::new("test-model", RngRoot::new(Some(1))),
                &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let resolver = chat_resolver();
        let resident = prepare_resident_dataset(
            dataset,
            resolver.as_ref(),
            "test-model",
            &DEFAULT_RESIDENT_DATASET_LOWERER,
        )
        .unwrap();
        let worker = WorkerMaterializationRecipe::from_resident_view(
            crate::dataset::ResidentDatasetView::full(resident),
            "test-model",
            std::sync::Arc::new(crate::dataset::EndpointRequestMaterializer),
            std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            4,
        )
        .build(resolver);
        let marker = aiperf_core::model::exchange::cache_bust::CacheBustMarker {
            target: aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix,
            text: "[rid:3af359325ea9]\n\n".into(),
        };
        let rebuilt = worker
            .materialize(
                &aiperf_core::model::exchange::credit::CreditIdentity {
                    conversation_id: "solo".into(),
                    x_correlation_id: "worker-session".into(),
                    turn_index: 0,
                    num_turns: 2,
                    cache_bust: Some(marker.clone()),
                },
                uuid::Uuid::nil(),
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(rebuilt.cache_bust, Some(marker.clone()));
        let payload: serde_json::Value =
            serde_json::from_slice(&rebuilt.request_body.as_ref().unwrap().to_wire().unwrap())
                .unwrap();
        assert_eq!(
            payload["messages"][0]["content"],
            format!("{}hello world", marker.text)
        );
        let unmarked = worker
            .materialize(
                &aiperf_core::model::exchange::credit::CreditIdentity {
                    conversation_id: "solo".into(),
                    x_correlation_id: "worker-session".into(),
                    turn_index: 0,
                    num_turns: 2,
                    cache_bust: None,
                },
                uuid::Uuid::from_u128(1),
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert!(unmarked.cache_bust.is_none());
        let payload: serde_json::Value =
            serde_json::from_slice(&unmarked.request_body.as_ref().unwrap().to_wire().unwrap())
                .unwrap();
        assert_eq!(payload["messages"][0]["content"], "hello world");
    }

    #[tokio::test]
    async fn public_resident_preparation_lowers_once_before_source_and_worker_use() {
        let dataset = LoaderRegistry::with_core_formats()
            .unwrap()
            .build_dataset(
                Some("single_turn"),
                &LoadConfig::new(DatasetSource::Inline(json!([
                    {"session_id":"solo","text":"hello world","output_length":4},
                ]))),
                &ComposeConfig::new("test-model", RngRoot::new(Some(1))),
                &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let resolver = chat_resolver();
        let lowerer = CountingLowerer(Cell::new(0));
        let resident =
            prepare_resident_dataset(dataset, resolver.as_ref(), "test-model", &lowerer).unwrap();

        let view = crate::dataset::ResidentDatasetView::full(resident);
        let source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
            view.clone(),
            "test-model",
            4,
            resolver,
        )
        .unwrap();
        source
            .session_for("solo", "source-session".into())
            .unwrap()
            .build_first_turn(None, Default::default())
            .unwrap();
        let worker = WorkerMaterializationRecipe::from_resident_view(
            view,
            "test-model",
            std::sync::Arc::new(crate::dataset::EndpointRequestMaterializer),
            std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            4,
        )
        .build(chat_resolver());
        worker
            .materialize(
                &aiperf_core::model::exchange::credit::CreditIdentity {
                    cache_bust: None,
                    conversation_id: "solo".into(),
                    x_correlation_id: "worker-session".into(),
                    turn_index: 0,
                    num_turns: 1,
                },
                uuid::Uuid::nil(),
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();

        assert_eq!(
            lowerer.0.get(),
            1,
            "public scheduled preparation lowers once; source and worker only consume the resident dataset"
        );
    }

    #[tokio::test]
    async fn input_payloads_keep_resident_view_position_order() {
        let dataset = LoaderRegistry::with_core_formats()
            .unwrap()
            .build_dataset(
                Some("single_turn"),
                &LoadConfig::new(DatasetSource::Inline(json!([
                    {"session_id":"zeta","text":"first","output_length":4},
                    {"session_id":"alpha","text":"second","output_length":4},
                    {"session_id":"mu","text":"third","output_length":4},
                ]))),
                &ComposeConfig::new("test-model", RngRoot::new(Some(1))),
                &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
            )
            .await
            .unwrap();
        let resolver = chat_resolver();
        let resident = prepare_resident_dataset(
            dataset,
            resolver.as_ref(),
            "test-model",
            &DEFAULT_RESIDENT_DATASET_LOWERER,
        )
        .unwrap();
        let source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
            crate::dataset::ResidentDatasetView::full(resident),
            "test-model",
            4,
            resolver,
        )
        .unwrap();

        let sessions = source.build_input_payloads().unwrap().unwrap();

        assert_eq!(
            sessions
                .iter()
                .map(|session| session.session_id.as_str())
                .collect::<Vec<_>>(),
            ["zeta", "alpha", "mu"],
            "inputs.json must retain the supplied resident view's position order"
        );
    }

    /// A resolver that can select Chat or Responses for one authored window.
    #[derive(Debug)]
    struct GrpcSwitchingResolver {
        table: std::rc::Rc<aiperf_core::endpoints::PreparedEndpointTable>,
        chat: aiperf_core::model::exchange::credit::PreparedEndpointReference,
        responses: aiperf_core::model::exchange::credit::PreparedEndpointReference,
    }

    impl PreparedTurnEndpointResolver for GrpcSwitchingResolver {
        fn resolve(&self, name: Option<&str>) -> anyhow::Result<ResolvedPreparedEndpoint<'_>> {
            let reference = match name {
                None | Some("chat") => &self.chat,
                Some("responses") => &self.responses,
                Some(other) => anyhow::bail!("unprepared endpoint {other:?}"),
            };
            let endpoint = self.table.get(reference.key)?;
            Ok(ResolvedPreparedEndpoint {
                reference: reference.clone(),
                endpoint,
            })
        }
    }

    fn grpc_switching_fixture() -> (
        crate::dataset::Dataset,
        std::rc::Rc<dyn PreparedTurnEndpointResolver>,
    ) {
        use crate::dataset::model::{Conversation, ConversationContextMode, Turn as DatasetTurn};
        use aiperf_core::segment_store::layered::LayeredSegmentBuilder;

        let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
        let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
        let prepare = |table: &mut aiperf_core::endpoints::PreparedEndpointTable, name: &str| {
            let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new(name).unwrap();
            let endpoint = registry
                .prepare(
                    &endpoint_id,
                    aiperf_core::endpoints::RawEndpointConfig::default(),
                )
                .unwrap();
            let key = table.push(endpoint).unwrap();
            aiperf_core::model::exchange::credit::PreparedEndpointReference { key, endpoint_id }
        };
        let chat = prepare(&mut table, "chat");
        let responses = prepare(&mut table, "responses");
        let resolver: std::rc::Rc<dyn PreparedTurnEndpointResolver> =
            std::rc::Rc::new(GrpcSwitchingResolver {
                table: std::rc::Rc::new(table),
                chat,
                responses,
            });

        let mut store = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("switch");
        for index in 0..2 {
            let messages = json!([{"role": "user", "content": format!("q{index}")}]);
            conversation.turns.push(DatasetTurn {
                raw_messages: Some(
                    store
                        .intern_raw(bytes::Bytes::from(serde_json::to_vec(&messages).unwrap()))
                        .unwrap(),
                ),
                input_tokens: Some(5),
                endpoint: (index == 0).then(|| "responses".to_owned()),
                ..DatasetTurn::default()
            });
        }
        let dataset = crate::dataset::Dataset::new(
            vec![conversation],
            std::sync::Arc::new(store.freeze().unwrap()),
            std::sync::Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();
        (dataset, resolver)
    }

    fn grpc_capture_session(
        response_message: serde_json::Value,
    ) -> (
        crate::dataset::ConversationSession,
        NativeSessionEndpoint,
        std::rc::Rc<dyn PreparedTurnEndpointResolver>,
    ) {
        use crate::dataset::model::SessionId;

        let (mut dataset, resolver) = grpc_switching_fixture();
        dataset.lower_programs(resolver.as_ref(), "model").unwrap();
        let mut session = crate::dataset::ConversationSession::new(
            std::sync::Arc::new(dataset),
            SessionId::from("switch"),
        )
        .unwrap();
        session.advance_to(0).unwrap();
        let endpoint = NativeSessionEndpoint::Prepared {
            primary_model_name: "model".into(),
            endpoint_resolver: resolver.clone(),
        };
        let commit = Box::new(aiperf_core::endpoints::GrpcSequenceCommit {
            assistant_turn: Some(aiperf_core::endpoints::models::Turn {
                role: Some("assistant".into()),
                raw_messages: Some(vec![response_message]),
                ..aiperf_core::endpoints::models::Turn::default()
            }),
        });
        let response = aiperf_core::model::exchange::credit::TurnResponse {
            text: String::new(),
            assistant_message: None,
            assistant_raw_messages: None,
            output_token_ids: None,
            client_completion_tokens: None,
            completion_tokens: Some(7),
            terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
        };
        capture_committed_reply(&endpoint, &mut session, response, commit).unwrap();
        (session, endpoint, resolver)
    }

    /// The gRPC committed path neutralizes a text-only producer reply and the
    /// next turn renders it in the destination dialect.
    #[test]
    fn grpc_committed_text_reply_switches_chat_responses_chat() {
        use aiperf_core::model::exchange::credit::CreditPhase;
        use aiperf_core::model::exchange::endpoint::Overrides;

        let (mut session, _, resolver) = grpc_capture_session(json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{
                "type": "output_text",
                "text": "answer one",
                "annotations": [],
            }],
        }));
        session.advance_to(1).unwrap();
        let chat = resolver.resolve(None).unwrap();
        let request = session
            .materialize_prepared(
                &crate::dataset::request::EndpointRequestMaterializer,
                chat.endpoint,
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();
        let body: serde_json::Value =
            serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert!(
            body["messages"]
                .as_array()
                .unwrap()
                .contains(&json!({"role": "assistant", "content": "answer one"})),
            "gRPC captured text must render as a Chat message: {body}"
        );
    }

    /// The gRPC committed path keeps a tool reply's producing representation
    /// and refuses to splice it into Chat.
    #[test]
    fn grpc_committed_tool_reply_refuses_another_representation() {
        use aiperf_core::model::exchange::credit::CreditPhase;
        use aiperf_core::model::exchange::endpoint::Overrides;

        let (mut session, _, resolver) = grpc_capture_session(json!({
            "type": "function_call",
            "call_id": "call-1",
            "name": "lookup",
            "arguments": "{}",
        }));
        session.advance_to(1).unwrap();
        let chat = resolver.resolve(None).unwrap();
        let error = session
            .materialize_prepared(
                &crate::dataset::request::EndpointRequestMaterializer,
                chat.endpoint,
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap_err();
        assert!(
            error.to_string().contains("cannot be replayed under"),
            "expected a typed representation refusal, got: {error}"
        );
    }

    // -- multi-turn session cache retention --------------------------------

    /// A cache value whose hard-pin state the tests control.
    #[derive(Clone)]
    struct PinnedValue {
        id: u64,
        pinned: bool,
    }

    fn pinned_by_flag(_key: &str, value: &PinnedValue) -> bool {
        value.pinned
    }

    fn ordinary(id: u64) -> PinnedValue {
        PinnedValue { id, pinned: false }
    }

    #[test]
    fn session_cache_bounds_match_the_oracle() {
        // Environment.WORKER.SESSION_CACHE_MAX_ENTRIES (default 100000,
        // ge=1, le=10000000).
        assert_eq!(DEFAULT_MAX_SESSIONS, 100_000);
        assert_eq!(MIN_SESSIONS_BOUND, 1);
        assert_eq!(MAX_SESSIONS_BOUND, 10_000_000);
    }

    /// Under the cap nothing is evicted and every entry keeps its state: the
    /// bound must not change a healthy run.
    #[test]
    fn session_cache_under_the_cap_retains_every_entry() {
        let mut cache = SessionCache::with_test_capacity(3, "test");
        cache.insert("a".into(), 1).unwrap();
        cache.insert("b".into(), 2).unwrap();
        cache.insert("c".into(), 3).unwrap();

        assert_eq!(cache.len(), 3);
        assert_eq!(cache.evicted(), 0, "no eviction under the cap");
        assert!(!cache.cap_warning_shown);
        for (key, expected) in [("a", 1), ("b", 2), ("c", 3)] {
            assert_eq!(cache.get_cloned(key), Some(expected));
        }
        assert_eq!(cache.len(), 3);
    }

    #[test]
    fn session_cache_exceeding_the_cap_evicts_oldest_first() {
        let mut cache = SessionCache::with_test_capacity(2, "test");
        cache.insert("a".into(), 1).unwrap();
        cache.insert("b".into(), 2).unwrap();

        cache.insert("c".into(), 3).unwrap();

        assert_eq!(cache.len(), 2);
        assert_eq!(cache.evicted(), 1);
        assert!(
            cache.cap_warning_shown,
            "the first trim labels the condition"
        );
        assert_eq!(cache.peek("a"), None, "the oldest entry is evicted");
        assert_eq!(cache.peek("b"), Some(&2));
        assert_eq!(cache.peek("c"), Some(&3));
    }

    #[test]
    fn session_cache_reuse_promotes_recency() {
        let mut cache = SessionCache::with_test_capacity(2, "test");
        cache.insert("a".into(), 1).unwrap();
        cache.insert("b".into(), 2).unwrap();

        // Reusing "a" makes it the newest entry, so "b" is now the candidate.
        assert_eq!(cache.get_cloned("a"), Some(1));
        cache.insert("c".into(), 3).unwrap();

        assert_eq!(cache.evicted(), 1);
        assert_eq!(
            cache.peek("b"),
            None,
            "the reused entry is not the one evicted"
        );
        assert_eq!(cache.peek("a"), Some(&1));
        assert_eq!(cache.peek("c"), Some(&3));
    }

    /// A hard-pinned entry outlives cap pressure — with a warning naming the
    /// over-cap state, never a silent overrun.
    #[test]
    fn session_cache_keeps_a_hard_pin_over_the_cap_and_warns() {
        let mut cache = SessionCache::with_capacity(Ok(1), "test", Some(pinned_by_flag));
        cache
            .insert(
                "pin".into(),
                PinnedValue {
                    id: 0,
                    pinned: true,
                },
            )
            .unwrap();
        cache
            .insert(
                "other-pin".into(),
                PinnedValue {
                    id: 1,
                    pinned: true,
                },
            )
            .unwrap();

        assert_eq!(cache.len(), 2, "hard pins stay resident past the cap");
        assert_eq!(cache.evicted(), 0, "a pinned entry is never evicted");
        assert!(cache.pinned_overflow_warning_shown);

        // An ordinary entry inserted beside them is the one that goes.
        cache.insert("ordinary".into(), ordinary(2)).unwrap();
        assert_eq!(cache.evicted(), 1);
        assert!(cache.peek("ordinary").is_none());
        assert_eq!(cache.peek("pin").map(|value| value.id), Some(0));
        assert_eq!(cache.peek("other-pin").map(|value| value.id), Some(1));
    }

    #[test]
    fn session_cache_overflow_does_not_rescan_pinned_entries() {
        struct CountedPin {
            is_pinned: bool,
            evaluations: std::rc::Rc<Cell<usize>>,
        }

        fn counted_pin(_key: &str, value: &CountedPin) -> bool {
            value.evaluations.set(value.evaluations.get() + 1);
            value.is_pinned
        }

        let evaluations = std::rc::Rc::new(Cell::new(0));
        let mut cache = SessionCache::with_capacity(Ok(1), "test", Some(counted_pin));
        for index in 0..256 {
            cache
                .insert(
                    format!("pin-{index}"),
                    CountedPin {
                        is_pinned: true,
                        evaluations: evaluations.clone(),
                    },
                )
                .unwrap();
            assert!(cache.evictable_recency.is_empty());
            assert_eq!(evaluations.get(), index + 1);
        }
        assert_eq!(cache.len(), 256);
        assert_eq!(cache.evicted(), 0);
        assert!(cache.pinned_overflow_warning_shown);
        assert!(!cache.cap_warning_shown);
        assert!(cache.get_mut("pin-0").is_some());
        assert_eq!(evaluations.get(), 256, "reuse does not reclassify a pin");

        // Each insert evaluates only the new value; it does not revisit any
        // of the 256 pinned entries while finding the sole eviction candidate.
        for index in 0..32 {
            cache
                .insert(
                    format!("ordinary-{index}"),
                    CountedPin {
                        is_pinned: false,
                        evaluations: evaluations.clone(),
                    },
                )
                .unwrap();
            assert_eq!(evaluations.get(), 257 + index);
            assert!(cache.evictable_recency.is_empty());
            assert_eq!(cache.evicted(), index as u64 + 1);
            assert_eq!(cache.len(), 256);
        }
        assert!(cache.cap_warning_shown);
        assert!(cache.remove("pin-0").is_some());
        assert_eq!(evaluations.get(), 288, "removal does not reclassify pins");
        assert_eq!(cache.len(), 255);
    }

    #[test]
    fn session_cache_eviction_index_tracks_touch_replace_and_remove() {
        fn assert_index(cache: &SessionCache<PinnedValue>) {
            let expected: std::collections::BTreeMap<_, _> = cache
                .entries
                .iter()
                .filter_map(|(key, entry)| {
                    entry
                        .eviction_sequence
                        .map(|sequence| (sequence, key.clone()))
                })
                .collect();
            assert_eq!(cache.evictable_recency, expected);
        }

        let mut cache = SessionCache::with_capacity(Ok(3), "test", Some(pinned_by_flag));
        cache
            .insert(
                "pin".into(),
                PinnedValue {
                    id: 0,
                    pinned: true,
                },
            )
            .unwrap();
        cache.insert("a".into(), ordinary(1)).unwrap();
        cache.insert("b".into(), ordinary(2)).unwrap();
        assert_index(&cache);
        assert_eq!(cache.evictable_recency.len(), 2);
        cache.get_mut("a").unwrap().id = 3;
        assert_index(&cache);
        assert_eq!(cache.evictable_recency.first_key_value().unwrap().1, "b");
        assert_eq!(cache.get_cloned("a").unwrap().id, 3);
        assert_index(&cache);

        // Replacement reclassifies both directions and clears the old stamp.
        cache.insert("pin".into(), ordinary(4)).unwrap();
        cache
            .insert(
                "a".into(),
                PinnedValue {
                    id: 5,
                    pinned: true,
                },
            )
            .unwrap();
        assert_index(&cache);
        assert_eq!(cache.evictable_recency.len(), 2);
        assert!(cache.remove("b").is_some());
        assert!(cache.remove("absent").is_none());
        assert_index(&cache);
        assert_eq!(cache.evictable_recency.len(), 1);

        // Pin policy is admission-owned, not reevaluated after a mutable lookup.
        cache.get_mut("a").unwrap().pinned = false;
        assert_index(&cache);
        cache.insert("c".into(), ordinary(6)).unwrap();
        cache.insert("d".into(), ordinary(7)).unwrap();
        assert_index(&cache);
        assert!(!cache.contains_key("pin"));
        assert!(cache.contains_key("a"));
        assert_eq!(cache.evicted(), 1);

        cache.insert("a".into(), ordinary(8)).unwrap();
        assert_index(&cache);
        assert_eq!(cache.evictable_recency.len(), 3);
        cache.insert("e".into(), ordinary(9)).unwrap();
        assert_index(&cache);
        assert!(!cache.contains_key("c"));
        assert!(cache.contains_key("a"));
        assert_eq!(cache.evicted(), 2);
        assert!(cache.remove("d").is_some());
        assert_index(&cache);
        assert_eq!(cache.evictable_recency.len(), 2);
        assert!(cache.cap_warning_shown);
        assert!(!cache.pinned_overflow_warning_shown);
    }

    /// Both production caches still evict reconstructable histories under the
    /// real process-resolved cap; returning only one counter misses this case.
    #[tokio::test]
    async fn worker_reports_session_cache_evictions_from_both_caches() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::worker_reports_session_cache_evictions_from_both_caches"
            ),
            &[(SESSION_CACHE_MAX_ENTRIES_ENV, Some("1"))],
        ) {
            return;
        }
        let worker = vllm_grpc_worker(
            json!([
                {"text": "first user", "output_length": 4},
                {"text": "second user", "output_length": 4},
            ]),
            ConversationContextMode::MessageArrayWithResponses,
            None,
        )
        .await;
        for (index, id) in ["first", "second", "third"].into_iter().enumerate() {
            let mut credit = grpc_credit(0);
            credit.x_correlation_id = id.into();
            worker
                .materialize_grpc(
                    &credit,
                    uuid::Uuid::from_u128(index as u128 + 1),
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            assert_eq!(worker.grpc_sessions.borrow().evicted(), index as u64);
            if index < 2 {
                retain_ordinary_worker_session(
                    &worker,
                    &credit,
                    uuid::Uuid::from_u128(index as u128 + 10),
                );
                assert_eq!(worker.sessions.borrow().evicted(), index as u64);
            }
        }
        assert_eq!(worker.sessions.borrow().len(), 1);
        assert_eq!(worker.grpc_sessions.borrow().len(), 1);
        assert_eq!(worker.sessions.borrow().evicted(), 1);
        assert_eq!(worker.grpc_sessions.borrow().evicted(), 2);
        assert_eq!(worker.session_cache_evictions(), 3);
    }

    #[tokio::test]
    async fn worker_reconstructs_evicted_self_contained_grpc_history() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::worker_reconstructs_evicted_self_contained_grpc_history"
            ),
            &[(SESSION_CACHE_MAX_ENTRIES_ENV, Some("1"))],
        ) {
            return;
        }
        for (mode, expected) in [
            (
                ConversationContextMode::MessageArrayWithResponses,
                "second user",
            ),
            (
                ConversationContextMode::DeltasWithResponses,
                "before reset\nfirst user\nrecorded assistant\nsecond user",
            ),
        ] {
            let turns = json!([
                {"text": "before reset", "output_length": 4},
                {"text": "first user\nrecorded assistant", "output_length": 4},
                {"text": "second user", "output_length": 7},
                {"text": "third user", "output_length": 4},
            ]);
            let sequential = vllm_grpc_worker(turns.clone(), mode, None).await;
            let worker = vllm_grpc_worker(turns, mode, None).await;
            let mut first = grpc_credit(0);
            first.num_turns = 4;
            worker
                .materialize_grpc(
                    &first,
                    uuid::Uuid::from_u128(1),
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            let mut peer = first.clone();
            peer.x_correlation_id = "peer".into();
            worker
                .materialize_grpc(
                    &peer,
                    uuid::Uuid::from_u128(10),
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            assert!(
                !worker
                    .grpc_sessions
                    .borrow()
                    .contains_key("runtime-session")
            );
            assert_eq!(worker.session_cache_evictions(), 1);

            // Build the comparison through an unpressured, sequential walker,
            // using the same request ID so the prepared bytes compare exactly.
            for index in 0..2 {
                let mut credit = first.clone();
                credit.turn_index = index;
                sequential
                    .materialize_grpc(
                        &credit,
                        uuid::Uuid::from_u128(index as u128 + 1),
                        RawCapturePolicy::Disabled,
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    )
                    .unwrap();
            }
            let mut continuation = first.clone();
            continuation.turn_index = 2;
            let materialize = |worker: &WorkerMaterializer| {
                worker
                    .materialize_grpc(
                        &continuation,
                        uuid::Uuid::from_u128(3),
                        RawCapturePolicy::Disabled,
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    )
                    .unwrap()
            };
            let (reference_turn, reference_operation) = materialize(&sequential);
            let (turn, operation) = materialize(&worker);
            assert_eq!(operation_prompt(&operation), expected, "{mode:?}");
            assert_eq!(
                operation.request().messages(),
                reference_operation.request().messages()
            );
            assert_eq!(turn.uuid, reference_turn.uuid);
            assert_eq!(turn.conversation_id, reference_turn.conversation_id);
            assert_eq!(turn.x_correlation_id, reference_turn.x_correlation_id);
            assert_eq!(
                turn.request_correlation_id,
                reference_turn.request_correlation_id
            );
            assert_eq!(turn.turn_index, reference_turn.turn_index);
            assert_eq!(turn.num_turns, reference_turn.num_turns);
            assert_eq!(turn.input_tokens, reference_turn.input_tokens);
            assert_eq!(turn.input_length, reference_turn.input_length);
            assert_eq!(turn.max_output_tokens, reference_turn.max_output_tokens);
            assert_eq!(
                turn.max_output_tokens_authored,
                reference_turn.max_output_tokens_authored
            );
            assert_eq!(turn.effective_model, reference_turn.effective_model);
            assert_eq!(turn.timestamp_ms, reference_turn.timestamp_ms);
            assert_eq!(turn.delay_ms, reference_turn.delay_ms);
            assert_eq!(turn.streaming, reference_turn.streaming);
            assert_eq!(worker.session_cache_evictions(), 2);
            assert!(
                worker
                    .grpc_sessions
                    .borrow()
                    .contains_key("runtime-session")
            );
            assert!(!worker.grpc_sessions.borrow().pinned_overflow_warning_shown);

            let error = worker
                .materialize_grpc(
                    &continuation,
                    uuid::Uuid::from_u128(4),
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap_err();
            assert!(
                error.to_string().contains("expected turn 3, got 2"),
                "{error}"
            );
        }
    }

    #[tokio::test]
    async fn worker_rejects_raw_reset_history_for_canonical_text_grpc() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::worker_rejects_raw_reset_history_for_canonical_text_grpc"
            ),
            &[(SESSION_CACHE_MAX_ENTRIES_ENV, Some("1"))],
        ) {
            return;
        }
        let worker = vllm_grpc_worker(
            json!([
                {"text": "before reset", "output_length": 4},
                {"text": "first user\nrecorded assistant", "output_length": 4},
                {"text": "second user", "output_length": 7},
                {"text": "third user", "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithResponses,
            Some(1),
        )
        .await;
        let mut first = grpc_credit(0);
        first.num_turns = 4;
        worker
            .materialize_grpc(
                &first,
                uuid::Uuid::from_u128(1),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        let mut reset = grpc_credit(1);
        reset.num_turns = 4;
        let error = worker
            .materialize_grpc(
                &reset,
                uuid::Uuid::from_u128(2),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("text input requires exactly one canonical text part per turn"),
            "{error}"
        );
    }

    /// A reconstructed final turn has no future history to retain and must not
    /// displace a peer that still has a continuation.
    #[tokio::test]
    async fn worker_final_grpc_reconstruction_preserves_retained_peer() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::worker_final_grpc_reconstruction_preserves_retained_peer"
            ),
            &[(SESSION_CACHE_MAX_ENTRIES_ENV, Some("1"))],
        ) {
            return;
        }
        for mode in [
            ConversationContextMode::MessageArrayWithResponses,
            ConversationContextMode::DeltasWithResponses,
        ] {
            let worker = vllm_grpc_worker(
                json!([
                    {"text": "first user", "output_length": 4},
                    {"text": "second user", "output_length": 4},
                ]),
                mode,
                None,
            )
            .await;
            for (index, id) in ["a", "b"].into_iter().enumerate() {
                let mut credit = grpc_credit(0);
                credit.x_correlation_id = id.into();
                worker
                    .materialize_grpc(
                        &credit,
                        uuid::Uuid::from_u128(index as u128 + 1),
                        RawCapturePolicy::Disabled,
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    )
                    .unwrap();
            }
            assert_eq!(worker.session_cache_evictions(), 1);
            assert!(!worker.grpc_sessions.borrow().contains_key("a"));
            assert!(worker.grpc_sessions.borrow().contains_key("b"));

            for (index, id) in ["a", "b"].into_iter().enumerate() {
                let mut final_credit = grpc_credit(1);
                final_credit.x_correlation_id = id.into();
                let request_id = uuid::Uuid::from_u128(index as u128 + 10);
                let (_, operation) = worker
                    .materialize_grpc(
                        &final_credit,
                        request_id,
                        RawCapturePolicy::Disabled,
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    )
                    .unwrap();
                assert!(operation_prompt(&operation).contains("second user"));
                assert_eq!(worker.session_cache_evictions(), 1);
                assert!(!worker.grpc_sessions.borrow().contains_key("a"));
                assert!(worker.grpc_sessions.borrow().contains_key("b"));
                worker
                    .record_completed_response(
                        &final_credit,
                        request_id,
                        grpc_response("done"),
                        None,
                    )
                    .await
                    .unwrap();
                assert_eq!(worker.session_cache_evictions(), 1);
                assert_eq!(worker.grpc_sessions.borrow().len(), 1 - index);
            }
            assert!(worker.grpc_sessions.borrow().is_empty());
        }
    }

    /// Cap pressure must not discard replies that the authored dataset cannot
    /// reconstruct. Both caches pin these sessions, with explicit soft overflow.
    #[tokio::test]
    async fn worker_preserves_live_grpc_histories_past_the_soft_cap() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::worker_preserves_live_grpc_histories_past_the_soft_cap"
            ),
            &[(SESSION_CACHE_MAX_ENTRIES_ENV, Some("1"))],
        ) {
            return;
        }
        let worker = vllm_grpc_worker(
            json!([
                {"text": "first user", "output_length": 4},
                {"text": "second user", "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        for (index, id) in ["a", "b"].into_iter().enumerate() {
            let mut credit = grpc_credit(0);
            credit.x_correlation_id = id.into();
            let request_id = uuid::Uuid::from_u128(index as u128 + 1);
            worker
                .materialize_grpc(
                    &credit,
                    request_id,
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            worker
                .record_completed_response(
                    &credit,
                    request_id,
                    grpc_response(&format!("reply {id}")),
                    None,
                )
                .await
                .unwrap();
            retain_ordinary_worker_session(&worker, &credit, request_id);
        }
        assert_eq!(worker.grpc_sessions.borrow().len(), 2);
        assert_eq!(worker.sessions.borrow().len(), 2);
        assert_eq!(worker.session_cache_evictions(), 0);
        assert!(worker.grpc_sessions.borrow().pinned_overflow_warning_shown);
        assert!(worker.sessions.borrow().pinned_overflow_warning_shown);
        assert!(!worker.grpc_sessions.borrow().cap_warning_shown);
        for (index, id) in ["a", "b"].into_iter().enumerate() {
            let mut credit = grpc_credit(1);
            credit.x_correlation_id = id.into();
            let request_id = uuid::Uuid::from_u128(index as u128 + 10);
            let (_, operation) = worker
                .materialize_grpc(
                    &credit,
                    request_id,
                    RawCapturePolicy::Disabled,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            assert_eq!(
                operation_prompt(&operation),
                format!("first user\nreply {id}\nsecond user")
            );
            worker
                .record_completed_response(&credit, request_id, grpc_response("done"), None)
                .await
                .unwrap();
            assert!(!worker.grpc_sessions.borrow().contains_key(id));
            worker.close_session(id);
        }
        assert!(worker.grpc_sessions.borrow().is_empty());
        assert!(worker.sessions.borrow().is_empty());
        assert_eq!(worker.session_cache_evictions(), 0);
    }

    #[tokio::test]
    async fn worker_refuses_missing_captured_history_without_displacing_survivor() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::worker_refuses_missing_captured_history_without_displacing_survivor"
            ),
            &[(SESSION_CACHE_MAX_ENTRIES_ENV, Some("1"))],
        ) {
            return;
        }
        let worker = vllm_grpc_worker(
            json!([
                {"text": "first user", "output_length": 4},
                {"text": "second user", "output_length": 4},
            ]),
            ConversationContextMode::DeltasWithoutResponses,
            None,
        )
        .await;
        let mut survivor = grpc_credit(0);
        survivor.x_correlation_id = "survivor".into();
        worker
            .materialize_grpc(
                &survivor,
                uuid::Uuid::from_u128(1),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        retain_ordinary_worker_session(&worker, &survivor, uuid::Uuid::from_u128(1));
        let missing = grpc_credit(1);
        let grpc_error = worker
            .materialize_grpc(
                &missing,
                uuid::Uuid::from_u128(2),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap_err();
        let http_error = worker
            .materialize(
                &missing,
                uuid::Uuid::from_u128(3),
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap_err();
        for error in [grpc_error, http_error] {
            assert!(
                error.to_string().contains("live captured replies"),
                "{error}"
            );
        }
        assert_eq!(worker.session_cache_evictions(), 0);
        assert!(worker.grpc_sessions.borrow().contains_key("survivor"));
        assert!(worker.sessions.borrow().contains_key("survivor"));
        assert!(
            !worker
                .grpc_sessions
                .borrow()
                .contains_key("runtime-session")
        );
        assert!(!worker.sessions.borrow().contains_key("runtime-session"));
        survivor.turn_index = 1;
        let (_, operation) = worker
            .materialize_grpc(
                &survivor,
                uuid::Uuid::from_u128(4),
                RawCapturePolicy::Disabled,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(operation_prompt(&operation), "first user\nsecond user");
    }
}
