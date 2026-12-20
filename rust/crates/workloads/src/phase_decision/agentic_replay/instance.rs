// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical realized tree instances for the AgentX agentic-replay scheduler.
//!
//! A [`TreeInstance`] is one lane's realized session tree: a deterministic UUIDv8 root
//! (retained synthetically even when the root has no live stream) and one UUIDv8
//! per live member OCCURRENCE, minted at realization per the oracle's
//! `_snapshot_for` and never reused across instances. Instance identity is
//! occurrence-keyed;
//! template ids are static-fact lookups only. The same UUID graph, cache-bust
//! marker digest, and replay origin persist across the warmup→profiling
//! boundary through the pure [`WarmupHandoff`] DTO — no request bodies,
//! backends, or timers cross phases.
//!
//! Static facts come from the canonical [`TreeSpec`] (original unsliced
//! indices, branch objects with FORK/SPAWN/background/start facts, all observed
//! joins, and full original recorded intervals) and the lane's
//! [`LaneSnapshot`] (t\\*, live members at original cursors, completed
//! prefixes of every reachable stream, branch admission dispositions).

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use aiperf_core::dispatch::identity::{
    IdentityCoordinates, IdentityKind, IdentityScope, derive_uuid,
};
use aiperf_core::dispatch::turn::PreparedTurnResponse;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::cache_bust::base_trace_id;
use aiperf_core::model::exchange::cache_bust::build_cache_bust_marker;
use uuid::Uuid;

/// Resolve a declared source scope without borrowing its sampling RNG.
pub(super) fn source_identity_scope(
    source: &dyn crate::multiturn::ConversationSource,
    phase: super::AgenticPhase,
) -> anyhow::Result<IdentityScope> {
    anyhow::ensure!(
        source.identity_basis().is_some(),
        "agentic source has no declared identity basis"
    );
    Ok(IdentityScope {
        seed: source.identity_seed(),
        phase: format!(
            "{}:{}",
            source.identity_phase_scope(),
            match phase {
                super::AgenticPhase::Warmup => "Warmup",
                super::AgenticPhase::Profiling => "Profiling",
            }
        ),
        lane: source.identity_lane(),
        mint: source.identity_mint().unwrap_or_default(),
    })
}

pub(super) fn session_coordinate<'a>(
    identity: &'a IdentityScope,
    lane: usize,
    generation: u64,
    template: &'a str,
    occurrence: usize,
) -> Result<IdentityCoordinates<'a>, AgenticTreeError> {
    // Upper 32 bits identify the lane lifetime; lower 32 bits identify the
    // fork/member generation within it. Both dimensions are checked, not wrapped.
    let fork = u32::try_from(occurrence).map_err(|_| AgenticTreeError::InvalidTopology)?;
    let generation = u32::try_from(generation).map_err(|_| AgenticTreeError::InvalidTopology)?;
    let mut coordinate = identity.coordinate(
        template,
        (u64::from(generation) << 32) | u64::from(fork),
        occurrence as u64,
        0,
        0,
    );
    let lane = u32::try_from(lane).map_err(|_| AgenticTreeError::InvalidTopology)?;
    // The source scope owns the absolute worker; only the local-lane half is
    // assigned by this book. Sharded owners never share a coordinate space.
    coordinate.lane =
        aiperf_core::dispatch::identity::absolute_lane((identity.lane >> 32) as u32, lane);
    Ok(coordinate)
}

fn mint_session(
    identity: &IdentityScope,
    lane: usize,
    generation: u64,
    template: &str,
    occurrence: usize,
) -> Result<Uuid, AgenticTreeError> {
    let coordinate = session_coordinate(identity, lane, generation, template, occurrence)?;
    Ok(identity
        .mint
        .borrow_mut()
        .mint(IdentityKind::Session, coordinate)?)
}
use {
    crate::agentx::handoff::MemberHandoff, crate::agentx::handoff::TreeHandoff,
    crate::agentx::handoff::WarmupHandoff, crate::agentx::handoff::WarmupHandoffMode,
};
use {
    crate::agentx::trajectory_snapshot::BranchDisposition,
    crate::agentx::trajectory_snapshot::JoinMembership,
    crate::agentx::trajectory_snapshot::LaneSnapshot,
};

use crate::scheduling::scheduled::tree_owner::TreeSessionLease;
use {
    crate::scheduling::agentic_tree::AgenticLanePlan,
    crate::scheduling::agentic_tree::AgenticTreeError, crate::scheduling::agentic_tree::BranchSpec,
    crate::scheduling::agentic_tree::OriginalRecordedTurnInterval,
    crate::scheduling::agentic_tree::TreeSpec,
    crate::scheduling::agentic_tree::validate_join_declaration_order,
};
use {aiperf_core::dispatch::turn::SampledSession, aiperf_core::dispatch::turn::TurnToSend};

/// One branch's wiring within a tree shape: the declaring parent occurrence and
/// the child occurrence indices in source child-list order.
#[derive(Debug, Clone)]
pub struct BranchShape {
    /// Static source facts (mode, background, start, overlap, declaration).
    pub spec: BranchSpec,
    /// Occurrence index of the declaring parent.
    pub parent_occurrence: usize,
    /// Child occurrences, parallel to `spec.child_session_ids`.
    pub child_occurrences: Vec<usize>,
    /// Join gates consuming this branch, as shape-join indices.
    pub join_gates: Vec<usize>,
}

/// One consuming join within a tree shape, resolved to occurrences.
#[derive(Debug, Clone)]
pub struct JoinShape {
    /// Occurrence index of the gating parent.
    pub parent_occurrence: usize,
    /// ORIGINAL parent turn index whose dispatch waits on this gate.
    pub turn_index: usize,
    /// Logical branch identifier.
    pub branch_id: String,
    /// Required child occurrences, in source order (a child may repeat).
    pub required: Vec<usize>,
}

/// One member occurrence within a tree shape.
#[derive(Debug, Clone)]
pub struct ShapeMember {
    /// Canonical template conversation id.
    pub template_id: String,
    /// Declaring parent occurrence (`None` for the root).
    pub parent_occurrence: Option<usize>,
    /// Incoming branch index (`None` for the root).
    pub incoming_branch: Option<usize>,
    /// Static nesting depth (`0` = root).
    pub depth: u32,
}

/// Static per-tree shape: the full canonical occurrence list plus branch/join
/// wiring resolved to occurrence indices, derived from a [`TreeSpec`].
#[derive(Debug, Clone)]
pub struct TreeShape {
    /// Canonical root template id.
    pub root: String,
    /// Occurrence list: root first, then source branch-list × child-list order
    /// (repeated child templates repeat as distinct occurrences).
    pub members: Vec<ShapeMember>,
    /// Branch wiring in member/source-ordinal order.
    pub branches: Vec<BranchShape>,
    /// Join gates resolved to occurrence indices, in declaration order.
    pub joins: Vec<JoinShape>,
    /// Original recorded intervals per member template (position == original
    /// turn index, gap-free per the frozen `TreeSpec` contract).
    pub intervals: BTreeMap<String, Rc<Vec<OriginalRecordedTurnInterval>>>,
    /// Whether profiling gates turns on inferred cross-stream predecessors
    /// ([`TreeSpec::replay_dependencies`]).
    pub replay_dependencies: bool,
}

impl TreeShape {
    /// Resolve a [`TreeSpec`]'s static facts to occurrence wiring. Fails closed
    /// on branch/join references — and on join/declaration orderings whose
    /// parked gate could never release — that the builder contract rejects.
    pub fn build(spec: &TreeSpec) -> Result<Self, AgenticTreeError> {
        validate_join_declaration_order(spec)?;
        let mut intervals: BTreeMap<String, Vec<OriginalRecordedTurnInterval>> = BTreeMap::new();
        for interval in &spec.recorded_intervals {
            intervals
                .entry(interval.template_id.clone())
                .or_default()
                .push(interval.clone());
        }
        for (template, turns) in &intervals {
            if turns
                .iter()
                .enumerate()
                .any(|(position, interval)| interval.turn_index != position)
            {
                return Err(AgenticTreeError::InvalidInterval);
            }
            if template != &spec.root && !spec.lineage.contains_key(template) {
                return Err(AgenticTreeError::InvalidTopology);
            }
        }
        let intervals: BTreeMap<String, Rc<Vec<OriginalRecordedTurnInterval>>> = intervals
            .into_iter()
            .map(|(template, turns)| (template, Rc::new(turns)))
            .collect();

        let mut members = vec![ShapeMember {
            template_id: spec.root.clone(),
            parent_occurrence: None,
            incoming_branch: None,
            depth: 0,
        }];
        let mut first_occurrence: HashMap<&str, usize> =
            HashMap::from([(spec.root.as_str(), 0_usize)]);
        let mut branches = Vec::with_capacity(spec.branches.len());
        for branch in &spec.branches {
            let parent_occurrence = *first_occurrence
                .get(branch.parent_template.as_str())
                .ok_or(AgenticTreeError::InvalidTopology)?;
            let mut child_occurrences = Vec::with_capacity(branch.child_session_ids.len());
            for child in &branch.child_session_ids {
                // A branch child with no canonical source row (no lineage
                // entry) is a ghost: the oracle snapshot skips missing
                // children, so the shape skips it WITHOUT renumbering — later
                // siblings keep their source child-list order.
                let Some(lineage) = spec.lineage.get(child) else {
                    continue;
                };
                child_occurrences.push(members.len());
                members.push(ShapeMember {
                    template_id: child.clone(),
                    parent_occurrence: Some(parent_occurrence),
                    incoming_branch: Some(branches.len()),
                    depth: lineage.depth,
                });
                first_occurrence
                    .entry(child.as_str())
                    .or_insert(members.len() - 1);
            }
            branches.push(BranchShape {
                spec: branch.clone(),
                parent_occurrence,
                child_occurrences,
                join_gates: Vec::new(),
            });
        }

        let mut joins = Vec::with_capacity(spec.joins.len());
        for join in &spec.joins {
            let parent_occurrence = *first_occurrence
                .get(join.parent_template.as_str())
                .ok_or(AgenticTreeError::InvalidBranchReference)?;
            // The join's required children are a subsequence of the child lists
            // of the parent's branch objects sharing this logical branch id;
            // consume candidate occurrences in order so repeated templates map
            // to distinct occurrences.
            let candidates: Vec<usize> = branches
                .iter()
                .filter(|branch| {
                    branch.spec.parent_template == join.parent_template
                        && branch.spec.branch_id == join.branch_id
                })
                .flat_map(|branch| branch.child_occurrences.clone())
                .collect();
            let mut required = Vec::with_capacity(join.required_children.len());
            let mut cursor = 0;
            for child in &join.required_children {
                let mut found = None;
                while cursor < candidates.len() {
                    let occurrence = candidates[cursor];
                    cursor += 1;
                    if members[occurrence].template_id == *child {
                        found = Some(occurrence);
                        break;
                    }
                }
                required.push(found.ok_or(AgenticTreeError::InvalidBranchReference)?);
            }
            joins.push(JoinShape {
                parent_occurrence,
                turn_index: join.turn_index,
                branch_id: join.branch_id.clone(),
                required,
            });
        }
        // Second pass: record join indices on their branches (the candidate walk
        // above already borrowed branches immutably per join).
        for (join_idx, join) in joins.iter().enumerate() {
            for branch in &mut branches {
                if branch.spec.parent_template == spec.joins[join_idx].parent_template
                    && branch.spec.branch_id == join.branch_id
                {
                    branch.join_gates.push(join_idx);
                }
            }
        }
        Ok(Self {
            root: spec.root.clone(),
            members,
            branches,
            joins,
            intervals,
            replay_dependencies: spec.replay_dependencies,
        })
    }

    /// Turn count of a member template (0 when absent — never for members).
    pub fn turn_count(&self, template: &str) -> usize {
        self.intervals.get(template).map_or(0, |t| t.len())
    }

    /// The root stream's turn count.
    pub fn root_turn_count(&self) -> usize {
        self.turn_count(&self.root)
    }

    fn interval(&self, template: &str, index: usize) -> Option<&OriginalRecordedTurnInterval> {
        self.intervals.get(template)?.get(index)
    }

    /// Finite recorded request start of an original turn.
    pub fn timestamp_ms(&self, template: &str, index: usize) -> Option<f64> {
        self.interval(template, index)?.timestamp_ms
    }

    /// Finite recorded API duration of an original turn.
    pub fn api_time_ms(&self, template: &str, index: usize) -> Option<f64> {
        self.interval(template, index)?.api_time_ms
    }

    /// Finite recorded continuation delay of an original turn.
    pub fn delay_ms(&self, template: &str, index: usize) -> Option<f64> {
        self.interval(template, index)?.delay_ms
    }

    /// The first recorded timestamp of a stream (branch-start child-min
    /// fallback input).
    pub fn first_timestamp_ms(&self, template: &str) -> Option<f64> {
        self.timestamp_ms(template, 0)
    }

    /// A branch's effective start: the explicit recorded start, else the
    /// minimum over its children's first recorded timestamps (oracle
    /// `_branch_start_timestamp_ms`).
    pub fn branch_start_ms(&self, branch: &BranchShape) -> Option<f64> {
        branch.spec.start_timestamp_ms.or_else(|| {
            branch
                .child_occurrences
                .iter()
                .filter_map(|&occurrence| {
                    self.first_timestamp_ms(&self.members[occurrence].template_id)
                })
                .reduce(f64::min)
        })
    }

    /// A resumed cursor's origin-anchored dispatch offset (oracle
    /// `_handoff_replay_offset_ms` + `_handoff_delay_ms`): `max(0, ts[next] -
    /// origin)` when the next timestamp is finite, else the recorded
    /// end-to-start fallback chain (recorded `delay_ms` wins, then
    /// `next_ts - prev_ts - max(0, prev_api)`, else 0).
    pub fn offset_from_origin_ms(&self, template: &str, next_index: usize, origin_ms: f64) -> f64 {
        let inputs = crate::agentx::handoff::HandoffBaseDelayInputs {
            next_delay_ms: self.delay_ms(template, next_index),
            prev_timestamp_ms: next_index
                .checked_sub(1)
                .and_then(|prev| self.timestamp_ms(template, prev)),
            next_timestamp_ms: self.timestamp_ms(template, next_index),
            prev_api_time_ms: next_index
                .checked_sub(1)
                .and_then(|prev| self.api_time_ms(template, prev)),
        };
        crate::agentx::handoff::handoff_offset_ms(&inputs, origin_ms)
    }

    /// Recorded end-to-start continuation delay after a return at
    /// `prev_index`: the next turn's recorded `delay_ms` verbatim, missing or
    /// non-positive meaning immediate (oracle `_dispatch_next_turn`).
    pub fn continuation_delay_ms(&self, template: &str, next_index: usize) -> f64 {
        match self.delay_ms(template, next_index) {
            Some(delay) if delay > 0.0 => delay,
            _ => 0.0,
        }
    }

    /// The snapshot resume index of a stream: the first original turn with a
    /// finite recorded start at/after `t_star_ms` (the snapshot's own
    /// `next_index` predicate).
    pub fn next_index_at(&self, template: &str, t_star_ms: f64) -> Option<usize> {
        self.intervals
            .get(template)?
            .iter()
            .position(|interval| interval.timestamp_ms.is_some_and(|ts| ts >= t_star_ms))
    }

    /// The recorded branch-declaration instant of a join/branch parent turn.
    pub fn declaration_facts(&self, branch: &BranchShape) -> (Option<f64>, Option<f64>) {
        let parent = &self.members[branch.parent_occurrence];
        (
            self.timestamp_ms(&parent.template_id, branch.spec.declaring_turn_index),
            self.api_time_ms(&parent.template_id, branch.spec.declaring_turn_index),
        )
    }
}

/// Live-member lifecycle within one phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemberState {
    /// Created at realization but not yet causally fired (unborn branch child).
    Dormant,
    /// Playing or eligible to play this phase.
    Live,
    /// Reached a terminal outcome this run (final return, failure, or a fully
    /// completed recorded prefix at snapshot).
    Terminal,
}

/// One member occurrence of a realized tree instance.
#[derive(Debug)]
pub struct MemberInstance {
    /// Canonical template id (static-fact lookups and replay-gate keys only).
    pub template_id: String,
    /// Occurrence ordinal in the tree shape.
    pub occurrence: usize,
    /// This occurrence's session UUID — minted when the occurrence goes live
    /// (snapshot admission or causal fire), `Some(root_uuid)` for the root.
    pub session_id: Option<String>,
    /// ORIGINAL next turn index (the logical cursor; advances on return).
    pub next_index: usize,
    /// Lifecycle state.
    pub state: MemberState,
    /// All observed consuming join memberships of this member.
    pub join_memberships: Vec<JoinMembership>,
    /// Phase-local native session (marker scalar bound before first build).
    pub session: Option<SampledSession>,
    /// How this member went live in the current phase (drives the ledger's
    /// refusal rollback variant).
    pub origin: RegistrationOrigin,
    /// The first replay dispatch admitted or accepted-for-tracking
    /// in the current replay stage (drives the causal first-issue rollback vs
    /// continuation-truncation split; quota deferral and gate retention are
    /// acceptance). Primer wire activity does NOT set this (a primer is not a
    /// replay dispatch). Reset at each phase's registration.
    pub first_disposition: FirstDisposition,
    /// Whether any turn of this member was BUILT in the current replay stage
    /// (drives the first-build-failure classification). Reset at each phase's
    /// registration.
    pub built_any: bool,
    /// Whether a dispatch timer (not a join deadline) is currently armed
    /// (set when armed, cleared when it fires; a still-armed timer at the
    /// phase boundary means the dispatch was canceled at the cutoff).
    pub pending_dispatch: bool,
    /// Original cursor whose dynamic join interception was bypassed. Later
    /// cursors retain their ordinary joins; handoff carries this via its waiting flag.
    pub(super) skip_join_at: Option<usize>,
}

/// Whether a live member registered by inheritance (snapshot/handoff) or by a
/// causal branch fire this phase (the ledger's refusal rollback variant
/// differs by origin — oracle 1064-1123 vs 932-950).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegistrationOrigin {
    /// Live at phase registration (snapshot-admitted or handoff-resumed).
    Seeded,
    /// Activated by a causal branch fire this phase.
    Fired,
}

/// The first replay dispatch disposition, retained across later trials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirstDisposition {
    /// No replay dispatch has yet been accepted.
    Pending,
    /// The first accepted dispatch was retained by the gate or pressure quota.
    Deferred,
    /// The first accepted dispatch reached the native issuer.
    Issued,
}

/// A retained request whose body may await its first eligible dispatch.
// Built turns retain the existing inline parking path; boxing would add an
// allocation to every parked warmup request and already-built continuation.
#[allow(clippy::large_enum_variant)]
pub enum ParkedTurn {
    /// A body already built by the owning session.
    Built(TurnToSend),
    /// An initial profiling join retains only its original request identity.
    Unbuilt {
        /// Canonical conversation template, not a runtime session UUID.
        conversation_id: String,
        /// Original request cursor.
        turn_index: usize,
    },
    /// A live continuation retains its prepared reply until eligible issue.
    UnbuiltContinuation {
        /// Realized tree identity; a recycled lane cannot consume this reply.
        root_uuid: Uuid,
        /// Canonical conversation template.
        conversation_id: String,
        /// Original next-request cursor.
        turn_index: usize,
        /// Planned session length retained from the preceding credit.
        num_turns: usize,
        /// Prior response prepared once by the owning session.
        response: PreparedTurnResponse,
    },
}

impl ParkedTurn {
    /// Canonical dataset identity shared by metadata and built requests.
    pub fn conversation_id(&self) -> &str {
        match self {
            Self::Built(turn) => &turn.conversation_id,
            Self::Unbuilt {
                conversation_id, ..
            }
            | Self::UnbuiltContinuation {
                conversation_id, ..
            } => conversation_id,
        }
    }

    /// Original request position, available without constructing its body.
    pub fn turn_index(&self) -> usize {
        match self {
            Self::Built(turn) => turn.turn_index,
            Self::Unbuilt { turn_index, .. } | Self::UnbuiltContinuation { turn_index, .. } => {
                *turn_index
            }
        }
    }
}

/// A join-deferred parent turn: release requires BOTH its recorded replay
/// deadline and every required child occurrence terminal (oracle
/// `PendingBranchJoin.can_release`).
pub struct ParkedJoin {
    /// Parent occurrence whose turn is parked.
    pub member: usize,
    /// Parent request identity or body, never yet submitted to the replay gate.
    pub turn: ParkedTurn,
    /// The absolute replay target computed before the join parked.
    pub target_ns: i64,
    /// Set by the deadline timer at `target_ns` (or at pressure zero-idle park
    /// time, where the deadline is immediately elapsed).
    pub deadline_elapsed: Rc<Cell<bool>>,
}

/// A permanently blocked gate. Snapshot the missing keys when the gate
/// parks, before a later child error can advance the cascade generation.
pub(super) struct PendingAbandonment {
    pub parent: usize,
    pub turn: usize,
    pub missing: Vec<String>,
}

/// One realized tree instance on a lane.
pub struct TreeInstance {
    /// Run/phase identity custody; live session ids survive handoff unchanged.
    pub identity: IdentityScope,
    /// Lane lifetime, advanced on recycling and warmup handoff.
    pub lane_generation: u64,
    /// Canonical root template id.
    pub root_template: String,
    /// Fresh instance root UUID (the native tree-owner lease identity); minted
    /// even for a rootless tree. Paired with [`Self::root_id`]: change the pair
    /// only through [`Self::set_root_uuid`], and read it through
    /// [`Self::root_uuid`].
    root_uuid: Uuid,
    /// The root's session id string (the lease identity), rendered once at
    /// realization and shared by every per-turn lookup instead of being
    /// re-formatted from `root_uuid` on each call.
    root_id: Rc<str>,
    /// Lane this instance occupies.
    pub lane: usize,
    /// Replay origin: sampled t\\* (initial) or root first recorded timestamp
    /// (recycled).
    pub origin_ms: f64,
    /// Bound cache-bust marker digest (12-hex session scalar), shared by every
    /// member session; `None` for `CacheBustTarget::None` and warmup-isolation
    /// targets (their constant marker is compiled into the program).
    pub marker_hex: Option<String>,
    /// Full minted cache-bust marker text, whitespace edges included, retained
    /// verbatim for the raw-record `cache_bust_marker` export field (oracle
    /// `Credit.cache_bust_marker`); `None` when the run's cache-bust target
    /// mints no marker. Never reconstructed from `marker_hex`.
    pub marker_text: Option<String>,
    /// Member occurrences in shape order.
    pub members: Vec<MemberInstance>,
    /// Which branches already fired (issue/return dedup; firing is also
    /// idempotent via dormant-only activation).
    pub fired_branches: Vec<bool>,
    /// Join-parked parent turns awaiting deadline AND child completion.
    pub parked_joins: Vec<ParkedJoin>,
    /// Rebuilt gates with a lost registration, pending only for diagnostics.
    /// A parent stops holding its lane open as soon as it is abandoned.
    pub(super) pending_abandonments: Vec<PendingAbandonment>,
    /// Per-parent fail-fast cascade generation, compared across a reply
    /// preparation yield. Empty on the default path.
    fail_fast_cascades: HashMap<usize, usize>,
    /// Join-blocked parents the fail-fast cascade abandoned.
    fail_fast_abandoned: HashSet<usize>,
    /// Children the fail-fast cascade detached from their parent.
    fail_fast_detached: HashSet<usize>,
    /// Branch index -> its parent's fail-fast cascade generation when the
    /// branch fired, recorded only for a branch fired after at least one
    /// cascade on that parent (see [`Self::fail_fast_gate_unsatisfiable`]).
    /// Empty on the default path.
    fail_fast_fire_generation: HashMap<usize, usize>,
    /// Turns currently retained by the phase replay gate under this root.
    pub gate_pending: usize,
    /// Dispatch/deadline timers currently armed for this instance.
    pub armed_timers: usize,
    /// The phase's native tree-owner lease (opened at phase start).
    pub lease: Option<TreeSessionLease>,
    /// The tree shape index within the phase's `Vec<TreeShape>`.
    pub shape_index: usize,
    /// Recorded completed prefixes from the snapshot/handoff — pure HISTORY
    /// facts for replay-gate seeding and the next handoff frontier. Kept
    /// strictly separate from occurrence lifecycle: an unborn branch's child
    /// replays causally from original turn 0 even when its recorded prefix is
    /// complete (oracle `start_branch_child` defaults `start_turn_index=0`).
    pub recorded_prefixes: BTreeMap<String, usize>,
}

impl TreeInstance {
    /// The instance's root UUID (the native tree-owner lease identity). Paired
    /// with [`Self::root_id`], which caches its rendered form; both change only
    /// through [`Self::set_root_uuid`].
    pub fn root_uuid(&self) -> Uuid {
        self.root_uuid
    }

    /// The root's session id string (the lease identity). A cheap refcounted
    /// handle: every caller that needs an owned `String` renders it explicitly.
    pub fn root_id(&self) -> Rc<str> {
        self.root_id.clone()
    }

    /// Replace the instance's root identity, keeping the cached rendered id in
    /// step with `root_uuid`.
    ///
    /// `root_uuid` and `root_id` are one identity; mutate the pair only through
    /// this method so the two never disagree.
    pub fn set_root_uuid(&mut self, root_uuid: Uuid) {
        self.root_uuid = root_uuid;
        self.root_id = root_uuid.to_string().into();
    }

    /// Whether any member still has or can still produce work this phase: live
    /// members, parked joins, gate-retained turns, armed timers, or dormant
    /// members whose declaring branch can still fire (parent not terminal).
    /// Quota-deferred members are `Live` and therefore block drain; a lane at
    /// budget recycles only when its tree actually drains before the
    /// phase-wide budget latch (the oracle draws the next root at drain and
    /// defers the fresh root's first turn into the handoff).
    pub fn has_pending_work(&self, shape: &TreeShape) -> bool {
        if !self.parked_joins.is_empty() || self.gate_pending > 0 || self.armed_timers > 0 {
            return true;
        }
        for member in &self.members {
            match member.state {
                // An abandoned fail-fast parent never issues again; a
                // detached child still replays and holds the tree open.
                MemberState::Live => {
                    if !self.fail_fast_abandoned.contains(&member.occurrence) {
                        return true;
                    }
                }
                MemberState::Terminal => {}
                MemberState::Dormant => {
                    // A dormant member whose declaring branch can still fire
                    // (its parent occurrence is not terminal, and no fail-fast
                    // abandoned ancestor cuts it off) is pending work.
                    let incoming = shape.members[member.occurrence].incoming_branch;
                    if let Some(branch) = incoming {
                        let parent = &self.members[shape.branches[branch].parent_occurrence];
                        if parent.state != MemberState::Terminal
                            && !self.cut_off_by_fail_fast(shape, member.occurrence)
                        {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Whether a dormant occurrence can never fire because a fail-fast
    /// abandoned parent sits on its declaring chain: walking up through
    /// dormant ancestors, the first abandoned parent makes every branch below
    /// it unreachable (its later turns, which would fire those branches, are
    /// never issued). The walk stops at the first non-dormant, non-abandoned
    /// ancestor, so the default path (no abandoned parent) is unchanged.
    fn cut_off_by_fail_fast(&self, shape: &TreeShape, occurrence: usize) -> bool {
        if self.fail_fast_abandoned.is_empty() {
            return false;
        }
        let mut current = occurrence;
        while let Some(branch) = shape.members[current].incoming_branch {
            let parent = shape.branches[branch].parent_occurrence;
            if self.fail_fast_abandoned.contains(&parent) {
                return true;
            }
            if self.members[parent].state != MemberState::Dormant {
                return false;
            }
            current = parent;
        }
        false
    }

    /// Mark a member terminal: authored final return, refusal/cancel settle,
    /// or a never-playing snapshot-excluded occurrence.
    pub fn mark_terminal(&mut self, occurrence: usize) {
        self.members[occurrence].state = MemberState::Terminal;
    }

    /// Whether the fail-fast cascade abandoned this join-blocked parent.
    pub fn is_fail_fast_abandoned(&self, occurrence: usize) -> bool {
        self.fail_fast_abandoned.contains(&occurrence)
    }

    /// Whether the fail-fast cascade detached this child from its parent.
    pub fn is_fail_fast_detached(&self, occurrence: usize) -> bool {
        self.fail_fast_detached.contains(&occurrence)
    }

    /// Whether a terminal-side stop of this member counts as a child outcome
    /// (`children_truncated`): not for a detached child that already
    /// registered; still for one whose first dispatch never landed. The contract is DAG-scoped
    /// fail-fast.
    pub fn counts_child_stop(&self, occurrence: usize) -> bool {
        !(self.fail_fast_detached.contains(&occurrence)
            && self.members[occurrence].first_disposition != FirstDisposition::Pending)
    }

    /// The fail-fast cascade generation of `parent` (0 when none ran).
    pub fn fail_fast_cascade_count(&self, parent: usize) -> usize {
        self.fail_fast_cascades.get(&parent).copied().unwrap_or(0)
    }

    /// Abandon a join-blocked parent: it never issues again, stops holding the
    /// tree open, and its unfired branches become unreachable.
    pub fn abandon_fail_fast_parent(&mut self, parent: usize) {
        self.fail_fast_abandoned.insert(parent);
    }

    /// Apply the DAG-scoped fail-fast cascade (`AIPERF_DAG_FAIL_FAST`) for a
    /// final error on a child of `parent`; returns whether the parent was
    /// parked (and is therefore abandoned). The contract is DAG-scoped fail-fast.
    ///
    /// Bumps the parent's cascade generation, drops and abandons a parked
    /// join, and detaches every live child of the parent. A live child is an
    /// unsettled child of an already-fired branch, so detaching it releases
    /// exactly the joins registered at cascade time ([`Self::join_satisfied`]
    /// treats a detached child as terminal); branches fired later gate
    /// normally, except at a turn that also joins an earlier-fired branch
    /// ([`Self::fail_fast_gate_unsatisfiable`]). A parent blocked but not yet
    /// parked is abandoned by the driver, which compares
    /// [`Self::fail_fast_cascade_count`] across its reply-preparation yield.
    pub fn fail_fast_abort_parent(&mut self, shape: &TreeShape, parent: usize) -> bool {
        *self.fail_fast_cascades.entry(parent).or_insert(0) += 1;
        let was_parked = self.parked_joins.iter().any(|join| join.member == parent);
        self.parked_joins.retain(|join| join.member != parent);
        if was_parked {
            self.abandon_fail_fast_parent(parent);
        }
        for (occurrence, member) in shape.members.iter().enumerate() {
            // The errored child is already terminal, so `Live` excludes it.
            if member.parent_occurrence == Some(parent)
                && self.members[occurrence].state == MemberState::Live
            {
                self.fail_fast_detached.insert(occurrence);
            }
        }
        was_parked
    }

    /// Whether a join gate's required children are all terminal or detached
    /// by a fail-fast cascade (which dropped their join registration).
    pub fn join_satisfied(&self, join: &JoinShape) -> bool {
        join.required.iter().all(|&child| {
            self.members[child].state == MemberState::Terminal
                || self.fail_fast_detached.contains(&child)
        })
    }

    /// All children at the gate have settled, irrespective of whether a
    /// prerequisite registration was lost during a fail-fast cascade.
    pub fn gate_drained(&self, shape: &TreeShape, parent: usize, turn: usize) -> bool {
        shape
            .joins
            .iter()
            .filter(|join| join.parent_occurrence == parent && join.turn_index == turn)
            .all(|join| self.join_satisfied(join))
    }

    /// The join gate (if any) that a member's next turn must satisfy: a gate on
    /// this occurrence at exactly its current original cursor with at least one
    /// required child not yet terminal. A gate whose children all completed
    /// before the snapshot never waits (oracle: pending join targets require a
    /// LIVE child).
    pub fn waiting_join<'a>(
        &self,
        shape: &'a TreeShape,
        occurrence: usize,
    ) -> Option<&'a JoinShape> {
        let member = &self.members[occurrence];
        if member.skip_join_at == Some(member.next_index) {
            return None;
        }
        let mut at_cursor = shape.joins.iter().filter(|join| {
            join.parent_occurrence == occurrence && join.turn_index == member.next_index
        });
        if self.fail_fast_gate_unsatisfiable(shape, occurrence, member.next_index) {
            return at_cursor.next();
        }
        at_cursor.find(|join| !self.join_satisfied(join))
    }

    /// Whether the fail-fast cascade left the gated turn `turn_index` of
    /// `parent` permanently unsatisfiable, as the oracle's rebuilt join is.
    ///
    /// The cascade pops every active and future join of the parent. A branch
    /// gating the turn that fires AFTER the cascade rebuilds that turn's join
    /// through `_ensure_future_join` (1415-1475), which seeds EVERY prereq key the
    /// gated turn declares (`_gated_turn_prereq_keys`, populated at 454)
    /// as an unregistered `PrereqState`; only a later fire of a branch with
    /// that key registers it (1066-1073, 1113-1120), and `PrereqState.is_done`
    /// (163-170) requires `registered`. A key whose only branches fired at or
    /// before the most recent cascade therefore never becomes done: the
    /// parent suspends at the turn and never issues it. With no
    /// branch gating the turn fired after the cascade no join exists, the
    /// parent passes, and native's [`Self::join_satisfied`] agrees (the old
    /// children are terminal or detached). The contract is DAG-scoped fail-fast.
    pub fn fail_fast_gate_unsatisfiable(
        &self,
        shape: &TreeShape,
        parent: usize,
        turn_index: usize,
    ) -> bool {
        self.inspect_fail_fast_gate(shape, parent, turn_index, |_| {})
    }

    /// Keep the ordinary cursor check allocation-free. Only a parked
    /// gate needs the names for the eventual diagnostic.
    pub(super) fn pending_abandonment(
        &self,
        shape: &TreeShape,
        parent: usize,
        turn: usize,
    ) -> Option<PendingAbandonment> {
        let mut missing = Vec::new();
        if !self.inspect_fail_fast_gate(shape, parent, turn, |branch| {
            missing.push(format!("SPAWN_JOIN:{branch}"));
        }) {
            return None;
        }
        Some(PendingAbandonment {
            parent,
            turn,
            missing,
        })
    }

    fn inspect_fail_fast_gate(
        &self,
        shape: &TreeShape,
        parent: usize,
        turn_index: usize,
        mut on_missing: impl FnMut(&str),
    ) -> bool {
        let generation = self.fail_fast_cascade_count(parent);
        if generation == 0 {
            return false;
        }
        let fired_since_cascade = |join_index: usize| {
            shape
                .branches
                .iter()
                .enumerate()
                .any(|(branch_index, branch)| {
                    branch.join_gates.contains(&join_index)
                        && self.fail_fast_fire_generation.get(&branch_index) == Some(&generation)
                })
        };
        let mut rebuilt = false;
        let mut unregistered = false;
        for (join_index, join) in shape.joins.iter().enumerate() {
            if join.parent_occurrence != parent || join.turn_index != turn_index {
                continue;
            }
            if fired_since_cascade(join_index) {
                rebuilt = true;
            } else {
                on_missing(&join.branch_id);
                unregistered = true;
            }
        }
        rebuilt && unregistered
    }

    /// Activate a fired branch's dormant children, returning their occurrence
    /// indices (idempotent: already-live/terminal children are skipped, which
    /// also makes issue/return double-fire harmless). Dormant cursors are
    /// always 0 — a causally fired child replays from its original turn 0.
    pub fn fire_branch(
        &mut self,
        shape: &TreeShape,
        branch_index: usize,
    ) -> Result<Vec<usize>, AgenticTreeError> {
        if self.fired_branches[branch_index] {
            return Ok(Vec::new());
        }
        self.fired_branches[branch_index] = true;
        let generation =
            self.fail_fast_cascade_count(shape.branches[branch_index].parent_occurrence);
        if generation > 0 {
            self.fail_fast_fire_generation
                .insert(branch_index, generation);
        }
        let mut activated = Vec::new();
        for &child in &shape.branches[branch_index].child_occurrences {
            let member = &mut self.members[child];
            if member.state == MemberState::Dormant {
                member.state = MemberState::Live;
                member.session_id = Some(
                    mint_session(
                        &self.identity,
                        self.lane,
                        self.lane_generation,
                        &member.template_id,
                        child,
                    )?
                    .to_string(),
                );
                member.join_memberships = join_memberships_for(shape, branch_index);
                member.origin = RegistrationOrigin::Fired;
                member.first_disposition = FirstDisposition::Pending;
                activated.push(child);
            }
        }
        Ok(activated)
    }

    /// Project the instance's pure logical handoff state (same UUID graph,
    /// marker digest, origin; cursors and frontier current).
    pub fn to_handoff(
        &self,
        shape: &TreeShape,
        completed_prefixes: BTreeMap<String, usize>,
    ) -> TreeHandoff {
        // Ever-lived members with unplayed original turns carry their cursor —
        // INCLUDING a member that went terminally not-OK mid-stream: the
        // oracle's `observe_credit_return` records every non-final credit, so
        // a failed stream resumes at its failed index + 1
        // (`_returned_credit_handoff_state`).
        // Dormant (never-fired) members re-derive causally next phase, and
        // prefix-complete members live on only in `completed_prefixes`.
        let members = self
            .members
            .iter()
            .filter(|member| {
                member.session_id.is_some()
                    && member.next_index < shape.turn_count(&member.template_id)
            })
            .map(|member| MemberHandoff {
                template_id: member.template_id.clone(),
                occurrence: member.occurrence,
                session_uuid: member.session_id.clone().unwrap_or_default(),
                next_turn_index: member.next_index,
                waiting_on_children: self.waiting_join(shape, member.occurrence).is_some(),
                join_memberships: member.join_memberships.clone(),
            })
            .collect();
        let fired_branches = shape
            .branches
            .iter()
            .zip(&self.fired_branches)
            .filter(|(_, fired)| **fired)
            .map(
                |(branch, _)| crate::agentx::trajectory_snapshot::BranchRef {
                    parent_template: branch.spec.parent_template.clone(),
                    source_branch_ordinal: branch.spec.source_order,
                },
            )
            .collect();
        TreeHandoff {
            root_template: self.root_template.clone(),
            root_uuid: self.root_id().to_string(),
            origin_ms: self.origin_ms,
            marker_hex: self.marker_hex.clone(),
            marker_text: self.marker_text.clone(),
            members,
            completed_prefixes,
            fired_branches,
        }
    }
}

/// All observed consuming join memberships a branch's children carry (oracle
/// `snapshot_annotations` preserves every observed membership).
fn join_memberships_for(shape: &TreeShape, branch_index: usize) -> Vec<JoinMembership> {
    let branch = &shape.branches[branch_index];
    branch
        .join_gates
        .iter()
        .map(|&join_idx| {
            let join = &shape.joins[join_idx];
            JoinMembership {
                parent_template: branch.spec.parent_template.clone(),
                branch_id: branch.spec.branch_id.clone(),
                target_turn_index: join.turn_index,
            }
        })
        .collect()
}

/// One global full-pass cursor: the next absolute draw and its exclusive stop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FullPassCursor {
    /// Next absolute sampler position to report, clamped to `stop`.
    pub next: u64,
    /// First absolute sampler position outside this full pass.
    pub stop: u64,
    /// Actual candidate attempts, including positions skipped as duplicates or
    /// rejected snapshots. `next` is `min(attempts, stop)`.
    pub attempts: u64,
    /// Root identities admitted during this full pass. Completion is based on
    /// this set, not on candidates or wire requests.
    pub covered: BTreeSet<String>,
    /// No uncovered identity could be admitted during one complete candidate
    /// pass. Once set, later lane drains terminate instead of spinning.
    pub exhausted: bool,
}

/// Per-run instance custody: the lane table plus the shared recycle sampler
/// cursor and cache-bust pass ledger, both continued across phases through the
/// handoff DTO.
pub struct InstanceBook {
    /// Global full-pass draw cursor, when `sessions: all` is active. Every lane
    /// shares the root order, but this mode also stops after the authored epoch.
    pub full_pass: Option<FullPassCursor>,
    /// Shared deterministic identity custody for this phase's instances.
    pub identity: IdentityScope,
    /// Per-lane draw counts, including loop cursors; ordinary roots are selected
    /// by the shared `recycle_draws` cursor instead.
    pub lane_recycle_draws: BTreeMap<usize, u64>,
    /// Authoritative lane lifetime counters, retained even for drained lanes.
    pub lane_generations: BTreeMap<usize, u64>,
    /// Live tree instance per absolute lane (`None` once drained pre-recycle).
    pub lanes: Vec<Option<TreeInstance>>,
    /// Recycle draws made so far (shared across phases).
    pub recycle_draws: u64,
    /// Base trace id -> highest minted cache-bust pass.
    pub recycle_pass: HashMap<String, i64>,
    /// Benchmark id for the cache-bust digest.
    pub benchmark_id: String,
    /// Cache-bust placement.
    pub cache_bust_target: CacheBustTarget,
}

impl InstanceBook {
    /// Realize the initial lane instances from the plan's snapshots, minting
    /// one marker per lane tree in absolute lane order. The oracle instead
    /// mints in primer-resolution order for mixed-primer wrapped lanes.
    pub fn realize_plan(
        plan: &AgenticLanePlan,
        shapes: &[TreeShape],
        shape_by_root: &HashMap<String, usize>,
        benchmark_id: String,
        cache_bust_target: CacheBustTarget,
        identity: IdentityScope,
    ) -> Result<Self, AgenticTreeError> {
        let mut book = Self {
            full_pass: None,
            identity,
            lane_recycle_draws: BTreeMap::new(),
            lane_generations: (0..plan.lanes.len()).map(|lane| (lane, 0)).collect(),
            lanes: Vec::with_capacity(plan.lanes.len()),
            recycle_draws: 0,
            recycle_pass: HashMap::new(),
            benchmark_id,
            cache_bust_target,
        };
        for (lane, snapshot) in plan.lanes.iter().enumerate() {
            let shape_index = *shape_by_root
                .get(&snapshot.root_id)
                .ok_or(AgenticTreeError::InvalidTopology)?;
            let shape = &shapes[shape_index];
            let marker_text = book.mint_marker(&snapshot.root_id, lane);
            let marker_hex = marker_text.as_deref().and_then(marker_digest_hex);
            book.lanes.push(Some(realize_snapshot(
                lane,
                snapshot,
                shape,
                shape_index,
                marker_hex,
                marker_text,
                book.identity.clone(),
            )?));
        }
        Ok(book)
    }

    /// Resume lane instances from a pure handoff DTO (same UUID graph, marker,
    /// origin; cursors and frontier carried).
    pub fn resume(
        handoff: &WarmupHandoff,
        shapes: &[TreeShape],
        shape_by_root: &HashMap<String, usize>,
        lane_count: usize,
        benchmark_id: String,
        cache_bust_target: CacheBustTarget,
        identity: IdentityScope,
    ) -> Result<Self, AgenticTreeError> {
        let mut lane_generations = handoff.lane_generations.clone();
        for lane in 0..lane_count {
            let next = lane_generations
                .get(&lane)
                .copied()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or(AgenticTreeError::InvalidTopology)?;
            lane_generations.insert(lane, next);
        }
        let mut lanes: Vec<Option<TreeInstance>> = (0..lane_count).map(|_| None).collect();
        for (&lane, tree) in &handoff.lanes {
            let shape_index = *shape_by_root
                .get(&tree.root_template)
                .ok_or(AgenticTreeError::InvalidTopology)?;
            let shape = &shapes[shape_index];
            let slot = lanes
                .get_mut(lane)
                .ok_or(AgenticTreeError::InvalidTopology)?;
            *slot = Some(resume_instance(
                lane,
                tree,
                shape,
                shape_index,
                identity.clone(),
                lane_generations[&lane],
            )?);
        }
        Ok(Self {
            full_pass: (!handoff.full_pass_covered.is_empty()
                && handoff.full_pass_covered.len() < shape_by_root.len())
            .then_some(FullPassCursor {
                next: 0,
                stop: 0,
                attempts: 0,
                covered: handoff.full_pass_covered.clone(),
                exhausted: false,
            }),
            identity,
            lane_recycle_draws: handoff.lane_recycle_draws.clone(),
            lane_generations,
            lanes,
            recycle_draws: handoff.recycle_draws,
            recycle_pass: handoff
                .recycle_pass
                .iter()
                .map(|(key, value)| (key.clone(), *value))
                .collect(),
            benchmark_id,
            cache_bust_target,
        })
    }

    /// Mint the next cache-bust pass for a tree's base trace and return the
    /// FULL marker text, whitespace edges included (oracle `resolve_tree_marker`:
    /// the pass bumps per fresh tree instance; warmup-isolation targets mint a
    /// constant compiled marker, so no session scalar is bound but the pass
    /// still advances). The bindable 12-hex digest is extracted from this text
    /// at the bind site (`marker_digest_hex`), never the reverse: the minted
    /// text is primary, retained verbatim for the raw-record export fields.
    pub fn mint_marker(&mut self, root_template: &str, lane: usize) -> Option<String> {
        if self.cache_bust_target == CacheBustTarget::None {
            return None;
        }
        let base = base_trace_id(root_template).to_string();
        let pass = self.recycle_pass.get(&base).copied().unwrap_or(-1) + 1;
        self.recycle_pass.insert(base.clone(), pass);
        build_cache_bust_marker(
            &self.benchmark_id,
            pass,
            lane as i64,
            &base,
            self.cache_bust_target,
        )
    }

    /// Start one global full pass at the run's actual sampler cursor. Initial
    /// lane snapshots and any inherited recycle draws are included in that cursor.
    pub fn start_full_pass(
        &mut self,
        phase_draw_base: u64,
        plan: &AgenticLanePlan,
    ) -> Result<(), AgenticTreeError> {
        if plan.loop_layout.is_some() {
            // AgentPerf v2's loop driver owns slice completion separately; its
            // lane-local loop is not the full-pass sampler.
            self.full_pass = None;
            return Ok(());
        }
        let attempts = phase_draw_base
            .checked_add(plan.sampler_draws)
            .and_then(|base| base.checked_add(self.recycle_draws))
            .ok_or(AgenticTreeError::InvalidTopology)?;
        let stop = phase_draw_base
            .checked_add(plan.recycle_roots.len() as u64)
            .ok_or(AgenticTreeError::InvalidTopology)?;
        let covered = self
            .full_pass
            .as_ref()
            .map_or_else(
                || {
                    self.lanes
                        .iter()
                        .filter_map(|lane| {
                            lane.as_ref().map(|instance| instance.root_template.clone())
                        })
                        .collect()
                },
                |cursor| cursor.covered.clone(),
            )
            .into_iter()
            .filter(|root| plan.recycle_roots.contains(root))
            .collect::<BTreeSet<_>>();
        self.full_pass = Some(FullPassCursor {
            next: attempts.min(stop),
            stop,
            attempts,
            covered,
            exhausted: false,
        });
        Ok(())
    }

    /// Continue the shared sequential root sampler in lane-drain order.
    /// Every examined position consumes a draw, including missing or empty roots.
    /// Search at most one full pool pass so an unspawnable pool cannot spin.
    ///
    /// A loop plan instead advances the lane along its own loop (oracle
    /// `next_loop_root`): one draw is one step, laps included, and an
    /// unspawnable next root leaves the lane dark exactly as the oracle's
    /// empty session does, without a second step.
    pub fn draw_recycle_root(
        &mut self,
        lane: usize,
        plan: &AgenticLanePlan,
        spawnable: impl Fn(&str) -> bool,
    ) -> Option<String> {
        if let Some(mut full_pass) = self.full_pass.clone() {
            if full_pass.exhausted {
                return None;
            }
            if plan.recycle_roots.is_empty() {
                full_pass.exhausted = true;
                full_pass.next = full_pass.stop;
                self.full_pass = Some(full_pass);
                return None;
            }
            // Every lane consumes one shared root sequence. The stop, not the
            // lane's local completion order, bounds this pass, so no root is
            // replayed and no root is stranded behind a peer's recycle. Bound
            // each call to one candidate epoch so unspawnable roots cannot
            // trap the runtime after every spawnable root has drained.
            let mut candidate_attempts = 0;
            while full_pass.covered.len() < plan.recycle_roots.len()
                && candidate_attempts < plan.recycle_roots.len()
            {
                candidate_attempts += 1;
                let position = full_pass.attempts as usize % plan.recycle_roots.len();
                full_pass.attempts = full_pass.attempts.checked_add(1)?;
                full_pass.next = full_pass.attempts.min(full_pass.stop);
                let root = plan.recycle_roots[position].clone();
                let lane_draw = self.lane_recycle_draws.entry(lane).or_default();
                *lane_draw = lane_draw.checked_add(1)?;
                self.recycle_draws = self.recycle_draws.checked_add(1)?;
                if !full_pass.covered.contains(&root) && spawnable(&root) {
                    self.full_pass = Some(full_pass);
                    return Some(root);
                }
            }
            full_pass.next = full_pass.stop;
            full_pass.exhausted = true;
            self.full_pass = Some(full_pass);
            return None;
        }
        if let Some(layout) = &plan.loop_layout {
            let mut cursor = self.loop_cursor(lane, layout)?;
            let root = layout.next_root(&mut cursor).to_owned();
            let draw = self.lane_recycle_draws.entry(lane).or_default();
            *draw = draw.checked_add(1)?;
            self.recycle_draws = self.recycle_draws.checked_add(1)?;
            return spawnable(&root).then_some(root);
        }
        if plan.recycle_roots.is_empty() {
            return None;
        }
        for _ in 0..plan.recycle_roots.len() {
            let position = plan.sampler_draws.checked_add(self.recycle_draws)?
                % plan.recycle_roots.len() as u64;
            let position = position as usize;
            let draw = self.lane_recycle_draws.entry(lane).or_default();
            *draw = draw.checked_add(1)?;
            self.recycle_draws = self.recycle_draws.checked_add(1)?;
            let root = &plan.recycle_roots[position];
            if spawnable(root) {
                return Some(root.clone());
            }
        }
        None
    }

    /// `lane`'s current place on `layout`: its initial entry advanced once
    /// per loop recycle so far. The per-lane draw count is the only state, so
    /// the place survives the warmup handoff with the draw cursors.
    pub fn loop_cursor(
        &self,
        lane: usize,
        layout: &crate::agentx::loop_layout::LoopLayout,
    ) -> Option<crate::agentx::loop_layout::LoopLaneCursor> {
        layout.cursor_after(
            lane,
            self.lane_recycle_draws.get(&lane).copied().unwrap_or(0),
        )
    }

    /// Derive a proposed next root before owner admission. It is claimed only
    /// by realization after admission, so a refused lease burns no identity.
    pub fn recycle_root_uuid(&self, lane: usize, root: &str) -> Result<Uuid, AgenticTreeError> {
        let generation = self
            .lane_generations
            .get(&lane)
            .copied()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or(AgenticTreeError::InvalidTopology)?;
        Ok(derive_uuid(
            IdentityKind::Session,
            session_coordinate(&self.identity, lane, generation, root, 0)?,
        ))
    }

    /// Realize a fresh turn-0 recycled tree on a drained lane under a
    /// pre-admitted `root_uuid`: fresh UUID graph, fresh marker pass, origin at
    /// the root's first recorded timestamp, every member dormant except the
    /// root at original index 0 (children fire causally). The caller admits
    /// the tree-owner lease FIRST so a refused admission never mints an
    /// identity graph or burns a marker pass.
    pub fn realize_recycle(
        &mut self,
        lane: usize,
        root_template: &str,
        root_uuid: Uuid,
        shapes: &[TreeShape],
        shape_by_root: &HashMap<String, usize>,
    ) -> Result<(), AgenticTreeError> {
        let generation = self
            .lane_generations
            .get(&lane)
            .copied()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or(AgenticTreeError::InvalidTopology)?;
        self.identity.mint.borrow_mut().admit_existing(
            root_uuid,
            IdentityKind::Session,
            session_coordinate(&self.identity, lane, generation, root_template, 0)?,
        )?;
        self.lane_generations.insert(lane, generation);
        let shape_index = *shape_by_root
            .get(root_template)
            .ok_or(AgenticTreeError::InvalidTopology)?;
        let shape = &shapes[shape_index];
        let marker_text = self.mint_marker(root_template, lane);
        let marker_hex = marker_text.as_deref().and_then(marker_digest_hex);
        let origin_ms = shape.first_timestamp_ms(&shape.root).unwrap_or(0.0);
        let mut members = Vec::with_capacity(shape.members.len());
        for (occurrence, member) in shape.members.iter().enumerate() {
            let is_root = member.parent_occurrence.is_none();
            members.push(MemberInstance {
                template_id: member.template_id.clone(),
                occurrence,
                session_id: if is_root {
                    Some(root_uuid.to_string())
                } else {
                    None
                },
                next_index: 0,
                state: if is_root && shape.turn_count(&member.template_id) > 0 {
                    MemberState::Live
                } else if is_root {
                    MemberState::Terminal
                } else {
                    MemberState::Dormant
                },
                join_memberships: Vec::new(),
                session: None,
                origin: RegistrationOrigin::Seeded,
                first_disposition: FirstDisposition::Pending,
                built_any: false,
                pending_dispatch: false,
                skip_join_at: None,
            });
        }
        self.lanes[lane] = Some(TreeInstance {
            identity: self.identity.clone(),
            lane_generation: generation,
            root_template: root_template.to_string(),
            root_uuid,
            root_id: root_uuid.to_string().into(),
            lane,
            origin_ms,
            marker_hex,
            marker_text,
            members,
            fired_branches: vec![false; shape.branches.len()],
            parked_joins: Vec::new(),
            pending_abandonments: Vec::new(),
            fail_fast_cascades: HashMap::new(),
            fail_fast_abandoned: HashSet::new(),
            fail_fast_detached: HashSet::new(),
            fail_fast_fire_generation: HashMap::new(),
            gate_pending: 0,
            armed_timers: 0,
            lease: None,
            shape_index,
            recorded_prefixes: BTreeMap::new(),
        });
        if let Some(cursor) = &mut self.full_pass {
            cursor.covered.insert(root_template.to_owned());
            if cursor.covered.len() >= shapes.len() {
                cursor.next = cursor.stop;
            }
        }
        Ok(())
    }

    /// Project every live lane into the pure cross-phase handoff DTO.
    pub fn to_handoff(
        &self,
        shapes: &[TreeShape],
        mut completed: impl FnMut(&TreeInstance) -> BTreeMap<String, usize>,
        mode: WarmupHandoffMode,
    ) -> WarmupHandoff {
        let lanes = self
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(lane, instance)| {
                let instance = instance.as_ref()?;
                let shape = &shapes[instance.shape_index];
                Some((lane, instance.to_handoff(shape, completed(instance))))
            })
            .collect();
        WarmupHandoff {
            lane_recycle_draws: self.lane_recycle_draws.clone(),
            lane_generations: self.lane_generations.clone(),
            lanes,
            recycle_draws: self.recycle_draws,
            recycle_pass: self
                .recycle_pass
                .iter()
                .map(|(key, value)| (key.clone(), *value))
                .collect(),
            full_pass_covered: self
                .full_pass
                .as_ref()
                .map(|cursor| cursor.covered.clone())
                .unwrap_or_default(),
            mode,
        }
    }
}

/// Extract the 12-hex digest from a rendered cache-bust marker
/// (`[rid:<hex>]` with either edge's whitespace).
fn marker_digest_hex(marker: &str) -> Option<String> {
    let start = marker.find("[rid:")? + "[rid:".len();
    let hex = marker.get(start..start + 12)?;
    (hex.bytes().all(|b| b.is_ascii_hexdigit())).then(|| hex.to_string())
}

/// Realize one lane's initial instance from its snapshot: the live member set
/// and original cursors come from the snapshot, occurrence identity from the
/// shape (root first, then branch-list × child-list order), completed prefixes
/// seed dormant cursors.
// These eight inputs retain distinct lane, snapshot, shape, marker and identity
// coordinates. A carrier would only bundle this one helper's arguments, without
// owning a shared invariant; keep the coordinates visible at its sole boundary.
#[allow(clippy::too_many_arguments)]
fn realize_snapshot(
    lane: usize,
    snapshot: &LaneSnapshot,
    shape: &TreeShape,
    shape_index: usize,
    marker_hex: Option<String>,
    marker_text: Option<String>,
    identity: IdentityScope,
) -> Result<TreeInstance, AgenticTreeError> {
    // Initial snapshots are always the first lane lifetime; recycle and resume
    // carry their own later generations through separate realization paths.
    let generation = 0;
    let root_uuid = mint_session(&identity, lane, generation, &snapshot.root_id, 0)?;
    let mut members: Vec<MemberInstance> = shape
        .members
        .iter()
        .enumerate()
        .map(|(occurrence, member)| {
            let is_root = occurrence == 0;
            MemberInstance {
                template_id: member.template_id.clone(),
                occurrence,
                session_id: is_root.then(|| root_uuid.to_string()),
                // The root tracks its recorded prefix until the snapshot's
                // live state overrides it; non-root dormant members keep
                // causal cursor 0 — a causally fired child replays from its
                // original turn 0 even when its recorded prefix is complete
                // (prefixes live on `recorded_prefixes` for gate seeding).
                next_index: if is_root {
                    snapshot
                        .completed_prefixes
                        .get(&member.template_id)
                        .copied()
                        .unwrap_or(0)
                } else {
                    0
                },
                state: if is_root {
                    // Rootless snapshot: the root kept metadata but has no live
                    // stream; its prefix covers every turn.
                    MemberState::Terminal
                } else {
                    MemberState::Dormant
                },
                join_memberships: Vec::new(),
                session: None,
                origin: RegistrationOrigin::Seeded,
                first_disposition: FirstDisposition::Pending,
                built_any: false,
                pending_dispatch: false,
                skip_join_at: None,
            }
        })
        .collect();

    // Map each snapshot live member to its occurrence. The snapshot EXCLUDES
    // prefix-complete and metadata-missing children, so a branch's live list
    // is a subsequence of its source child list — never index the live list
    // into the child list directly. Recompute each admitted branch's
    // live-eligible candidate occurrences with the snapshot's own predicates
    // (a next index at t*, plus the no-explicit-start future-first-turn
    // exclusion) and zip the two source-ordered lists; repeated child
    // templates stay stable because both sides preserve child-list order.
    for branch in shape.branches.iter() {
        let Some(seed) = snapshot.branches.iter().find(|seed| {
            seed.branch.parent_template == branch.spec.parent_template
                && seed.branch.source_branch_ordinal == branch.spec.source_order
        }) else {
            continue;
        };
        if seed.disposition != BranchDisposition::Activated {
            continue;
        }
        let start = shape.branch_start_ms(branch);
        let mut candidates = Vec::new();
        for &child in &branch.child_occurrences {
            let template = &shape.members[child].template_id;
            if shape.next_index_at(template, snapshot.t_star_ms).is_none() {
                continue; // fully pre-t* stream: no live state
            }
            if start.is_none()
                && shape
                    .first_timestamp_ms(template)
                    .is_some_and(|first| snapshot.t_star_ms < first)
            {
                continue; // no-start branch: a future-first-turn child is excluded
            }
            candidates.push(child);
        }
        if candidates.len() != seed.live_member_indices.len() {
            return Err(AgenticTreeError::SourceMismatch);
        }
        for (child, &member_index) in candidates.iter().zip(&seed.live_member_indices) {
            let live = &snapshot.members[member_index];
            if live.template_id != members[*child].template_id {
                return Err(AgenticTreeError::SourceMismatch);
            }
            let member = &mut members[*child];
            member.state = MemberState::Live;
            member.next_index = live.next_turn_index;
            member.join_memberships = live.join_memberships.clone();
            member.session_id = Some(
                mint_session(&identity, lane, generation, &member.template_id, *child)?.to_string(),
            );
        }
    }
    // The root's live state (present exactly when the snapshot retained one).
    if let Some(root_live) = snapshot
        .members
        .iter()
        .find(|member| member.incoming_branch.is_none())
    {
        let root = &mut members[0];
        root.state = MemberState::Live;
        root.next_index = root_live.next_turn_index;
    }

    // Branches admitted at the snapshot are already spawned: mark them fired so
    // the causal path never re-dispatches their live children. Unborn branches
    // stay dormant until their declaring turn issues/returns.
    let mut fired_branches = vec![false; shape.branches.len()];
    for (branch_index, branch) in shape.branches.iter().enumerate() {
        let admitted = snapshot
            .branches
            .iter()
            .find(|seed| {
                seed.branch.parent_template == branch.spec.parent_template
                    && seed.branch.source_branch_ordinal == branch.spec.source_order
            })
            .is_some_and(|seed| seed.disposition == BranchDisposition::Activated);
        if admitted {
            fired_branches[branch_index] = true;
        }
    }

    // Terminal settlement: a non-root member that did not go live is Terminal
    // exactly when its branch was ADMITTED at the snapshot (already spawned in
    // the recorded past — a prefix-complete or excluded child never plays, and
    // the oracle's join gates never expect it). An UNBORN branch's child stays
    // Dormant at causal cursor 0 regardless of its recorded prefix: it replays
    // from original turn 0 when its declaring turn fires the branch.
    for (occurrence, member) in members.iter_mut().enumerate() {
        if occurrence == 0 || member.state == MemberState::Live {
            continue;
        }
        let branch_fired = shape.members[occurrence]
            .incoming_branch
            .is_some_and(|branch_index| fired_branches[branch_index]);
        if branch_fired {
            member.state = MemberState::Terminal;
        }
    }

    Ok(TreeInstance {
        identity,
        lane_generation: generation,
        root_template: snapshot.root_id.clone(),
        root_uuid,
        root_id: root_uuid.to_string().into(),
        lane,
        origin_ms: snapshot.t_star_ms,
        marker_hex,
        marker_text,
        members,
        fired_branches,
        parked_joins: Vec::new(),
        pending_abandonments: Vec::new(),
        fail_fast_cascades: HashMap::new(),
        fail_fast_abandoned: HashSet::new(),
        fail_fast_detached: HashSet::new(),
        fail_fast_fire_generation: HashMap::new(),
        gate_pending: 0,
        armed_timers: 0,
        lease: None,
        shape_index,
        recorded_prefixes: snapshot.completed_prefixes.clone(),
    })
}

/// Resume one lane's instance from its handoff state: identical identity graph
/// and origin; live members restore their cursors; members absent from the DTO
/// restore as terminal exactly when their branch already fired (played out or
/// never playing), and stay dormant at causal cursor 0 when their branch has
/// not fired yet — recorded prefixes are gate-seeding history, not lifecycle.
fn resume_instance(
    lane: usize,
    tree: &TreeHandoff,
    shape: &TreeShape,
    shape_index: usize,
    identity: IdentityScope,
    generation: u64,
) -> Result<TreeInstance, AgenticTreeError> {
    let root_uuid =
        Uuid::parse_str(&tree.root_uuid).map_err(|_| AgenticTreeError::InvalidTopology)?;
    let mut live_by_occurrence: HashMap<usize, &MemberHandoff> = HashMap::new();
    for member in &tree.members {
        live_by_occurrence.insert(member.occurrence, member);
    }
    // The fired set is carried EXPLICITLY by the handoff — a branch admitted
    // at t* whose declaring turn is still ahead is indistinguishable from an
    // unborn branch by completed prefixes alone, and reconstructing from
    // parent prefixes would refire it and replay a completed child.
    let fired_branches: Vec<bool> = shape
        .branches
        .iter()
        .map(|branch| {
            tree.fired_branches.iter().any(|fired| {
                fired.parent_template == branch.spec.parent_template
                    && fired.source_branch_ordinal == branch.spec.source_order
            })
        })
        .collect();
    let mut members = Vec::with_capacity(shape.members.len());
    for (occurrence, shape_member) in shape.members.iter().enumerate() {
        let turn_count = shape.turn_count(&shape_member.template_id);
        let is_root = occurrence == 0;
        if let Some(live) = live_by_occurrence.get(&occurrence) {
            if live.template_id != shape_member.template_id {
                return Err(AgenticTreeError::SourceMismatch);
            }
            members.push(MemberInstance {
                template_id: shape_member.template_id.clone(),
                occurrence,
                session_id: Some(live.session_uuid.clone()),
                next_index: live.next_turn_index,
                state: MemberState::Live,
                join_memberships: live.join_memberships.clone(),
                session: None,
                origin: RegistrationOrigin::Seeded,
                first_disposition: FirstDisposition::Pending,
                built_any: false,
                pending_dispatch: false,
                skip_join_at: (!live.waiting_on_children).then_some(live.next_turn_index),
            });
        } else {
            let fired = is_root
                || shape_member
                    .incoming_branch
                    .is_some_and(|branch_index| fired_branches[branch_index]);
            members.push(MemberInstance {
                template_id: shape_member.template_id.clone(),
                occurrence,
                session_id: is_root.then(|| root_uuid.to_string()),
                // Dormant members replay causally from original turn 0; the
                // recorded prefix stays on `recorded_prefixes`.
                next_index: if fired { turn_count } else { 0 },
                state: if fired {
                    MemberState::Terminal
                } else {
                    MemberState::Dormant
                },
                join_memberships: Vec::new(),
                session: None,
                origin: RegistrationOrigin::Seeded,
                first_disposition: FirstDisposition::Pending,
                built_any: false,
                pending_dispatch: false,
                skip_join_at: None,
            });
        }
    }
    Ok(TreeInstance {
        identity,
        lane_generation: generation,
        root_template: tree.root_template.clone(),
        root_uuid,
        root_id: root_uuid.to_string().into(),
        lane,
        origin_ms: tree.origin_ms,
        marker_hex: tree.marker_hex.clone(),
        marker_text: tree.marker_text.clone(),
        members,
        fired_branches,
        parked_joins: Vec::new(),
        pending_abandonments: Vec::new(),
        fail_fast_cascades: HashMap::new(),
        fail_fast_abandoned: HashSet::new(),
        fail_fast_detached: HashSet::new(),
        fail_fast_fire_generation: HashMap::new(),
        gate_pending: 0,
        armed_timers: 0,
        lease: None,
        shape_index,
        recorded_prefixes: tree.completed_prefixes.clone(),
    })
}

#[cfg(test)]
mod tests;
