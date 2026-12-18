// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-owned streaming issue facts, deterministic policy, and authority vocabulary.
//!
//! This module deliberately stops before budget-owned receipt storage and
//! checkpoint integration. Ordinary owners can construct closed facts, but
//! only the host can construct a live decision or terminal failure outcome.
//!
//! An accepted move-only quarantine acknowledgement is retained by the
//! reporter and contributes the third root of [`HandledIssueCut`]; it is bound to
//! the exact barrier and receipt root it was minted against, so the
//! acknowledgement and the detailed receipt set can only commit together.

use std::{
    cell::{Cell, RefCell},
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt,
    mem::size_of,
    num::NonZeroU64,
    rc::Rc,
};

use async_trait::async_trait;
use bytes::Bytes;
use serde::{Deserialize, Deserializer, Serialize};

use super::{
    action::{
        ActionTerminalMembershipOutcomeView, CheckedActionFailureTerminalEvidenceView,
        CheckedActionTerminalMembershipView, FrozenActionInventoryView,
    },
    budget::{BudgetError, BudgetLease, BudgetedBytes, StreamingResourceBudget},
    failure::{OrdinaryStreamingFailure, StreamingFailureStage},
    identity::{
        ContentDigest, GlobalSequence, ImmutableObjectIdentity, StableActionId, StableRecordId,
        StableSessionKey,
    },
    progress::StreamRunIdentity,
    unit::{SourcePosition, StateBudgetFailureCode},
};

/// Maximum checked length, in bytes, of a stable component identifier.
///
/// The checked constructor enforces this bound, so it is a proven maximum for
/// every derived reservation rather than an authored cushion.
pub const MAX_COMPONENT_ID_BYTES: usize = 128;

/// Stable identifier for a reliability rule, failure code, or host component.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct StreamingIssueComponentId(String);

impl StreamingIssueComponentId {
    /// Construct a checked lowercase ASCII identifier.
    ///
    /// The retained allocation is shrunk toward its exact length so that budget
    /// charges computed from [`Self::retained_bytes`] track the real allocation
    /// rather than an oversized caller buffer.
    pub fn new(value: impl Into<String>) -> Result<Self, StreamingReliabilityError> {
        let mut value = value.into();
        let bytes = value.as_bytes();
        let is_valid_first = bytes.first().is_some_and(u8::is_ascii_lowercase);
        let is_valid_tail = bytes.get(1..).is_some_and(|tail| {
            tail.iter()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'_')
        });
        if !(1..=MAX_COMPONENT_ID_BYTES).contains(&bytes.len()) || !is_valid_first || !is_valid_tail
        {
            return Err(StreamingReliabilityError::InvalidComponentId);
        }
        value.shrink_to_fit();
        Ok(Self(value))
    }

    /// Borrow the checked stable identifier.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Return the retained heap bytes behind this identifier.
    ///
    /// The charge is the retained capacity, not the length, so a short
    /// identifier held in an oversized allocation cannot bypass the
    /// fixed-memory invariant.
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        self.0.capacity()
    }
}

impl TryFrom<String> for StreamingIssueComponentId {
    type Error = StreamingReliabilityError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

/// Frozen identity of one stream and its exact immutable source authority.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamingInputDomainIdentity {
    stream_identity: ContentDigest,
    source_identity: ImmutableObjectIdentity,
}

impl StreamingInputDomainIdentity {
    /// Bind a stream semantic identity to its immutable source authority.
    #[must_use]
    pub const fn new(
        stream_identity: ContentDigest,
        source_identity: ImmutableObjectIdentity,
    ) -> Self {
        Self {
            stream_identity,
            source_identity,
        }
    }

    /// Borrow the frozen stream semantic identity.
    #[must_use]
    pub const fn stream_identity(&self) -> &ContentDigest {
        &self.stream_identity
    }

    /// Borrow the exact immutable source identity.
    #[must_use]
    pub const fn source_identity(&self) -> &ImmutableObjectIdentity {
        &self.source_identity
    }
}

/// Scope whose ordinary work observed an issue.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case", deny_unknown_fields)]
pub enum StreamingIssueScope {
    /// Run-wide diagnostic work that loses no membership.
    Run,
    /// One immutable partition generation.
    Partition {
        /// Exact stream/source domain of the partition.
        input_domain: StreamingInputDomainIdentity,
        /// Immutable object generation that failed.
        object: ImmutableObjectIdentity,
    },
    /// One stable source record.
    Record {
        /// Exact stream/source domain of the record.
        input_domain: StreamingInputDomainIdentity,
        /// Stable record identity within the domain.
        record_id: StableRecordId,
    },
    /// One stable logical session.
    Session {
        /// Exact stream/source domain of the session.
        input_domain: StreamingInputDomainIdentity,
        /// Stable session identity within the domain.
        session_key: StableSessionKey,
    },
    /// One stable executable action.
    Action {
        /// Stable action identity in the host action sequence.
        action_id: StableActionId,
    },
    /// One derived exporter trial against a complete generation identity.
    Export {
        /// Stable exporter identity.
        exporter_id: StreamingIssueComponentId,
    },
}

impl StreamingIssueScope {
    /// Return the closed scope kind used by policy matching.
    #[must_use]
    pub const fn kind(&self) -> StreamingIssueScopeKind {
        match self {
            Self::Run => StreamingIssueScopeKind::Run,
            Self::Partition { .. } => StreamingIssueScopeKind::Partition,
            Self::Record { .. } => StreamingIssueScopeKind::Record,
            Self::Session { .. } => StreamingIssueScopeKind::Session,
            Self::Action { .. } => StreamingIssueScopeKind::Action,
            Self::Export { .. } => StreamingIssueScopeKind::Export,
        }
    }

    /// Borrow the exact input domain for an input-scoped issue.
    #[must_use]
    pub const fn input_domain(&self) -> Option<&StreamingInputDomainIdentity> {
        match self {
            Self::Partition { input_domain, .. }
            | Self::Record { input_domain, .. }
            | Self::Session { input_domain, .. } => Some(input_domain),
            Self::Run | Self::Action { .. } | Self::Export { .. } => None,
        }
    }

    /// Return the stable record identity when this is record-scoped.
    #[must_use]
    pub const fn record_id(&self) -> Option<StableRecordId> {
        match self {
            Self::Record { record_id, .. } => Some(*record_id),
            _ => None,
        }
    }

    /// Return the stable session identity when this is session-scoped.
    #[must_use]
    pub const fn session_key(&self) -> Option<StableSessionKey> {
        match self {
            Self::Session { session_key, .. } => Some(*session_key),
            _ => None,
        }
    }

    /// Return the stable action identity when this is action-scoped.
    #[must_use]
    pub const fn action_id(&self) -> Option<StableActionId> {
        match self {
            Self::Action { action_id } => Some(*action_id),
            _ => None,
        }
    }

    /// Borrow the exporter identity when this is export-scoped.
    #[must_use]
    pub const fn exporter_id(&self) -> Option<&StreamingIssueComponentId> {
        match self {
            Self::Export { exporter_id, .. } => Some(exporter_id),
            _ => None,
        }
    }
}

/// Reliability class asserted by one closed typed observation.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamingIssueClass {
    /// The same operation may succeed after bounded retry.
    Retryable,
    /// The named input cannot succeed under the validated plan.
    Permanent,
    /// The observation contradicts a host-verified runtime invariant.
    Invariant,
    /// Explicit bounded capacity is currently unavailable.
    Capacity,
}

/// Terminal invariant classification available only through the host classifier.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamingTerminalInvariant {
    /// Logical run authority does not match.
    RunAuthorityMismatch,
    /// Frozen immutable source authority does not match.
    SourceIdentityAuthorityMismatch,
    /// Publication proof does not match committed authority.
    PublicationProofMismatch,
    /// Writer lease authority does not match.
    WriterLeaseMismatch,
    /// A compare-and-swap expectation does not match.
    CasExpectationMismatch,
    /// Runtime security authority does not match.
    SecurityAuthorityMismatch,
    /// One stable identity names conflicting semantic content.
    ConflictingStableContent,
    /// Truthful stable ordering cannot be represented.
    ImpossibleTruthfulOrdering,
    /// A truthful watermark cannot be represented.
    ImpossibleTruthfulWatermark,
    /// A truthful checkpoint cut cannot be represented.
    ImpossibleTruthfulCut,
    /// A frozen semantic input drifted after preparation.
    FrozenSemanticDrift,
    /// Resource, membership, metric, receipt, or result accounting is corrupt.
    AccountingCorruption,
}

/// Host-selected issue disposition.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamingIssueDisposition {
    /// Retry under the frozen policy.
    Retry,
    /// Pause until bounded capacity becomes available.
    Backpressure,
    /// Exclude one invalid record or session under durable evidence.
    Quarantine,
    /// Advance past one immutable input partition under durable evidence.
    Hole,
    /// Continue a run-scoped diagnostic proven to lose no membership.
    Continue,
    /// Finalize one failed action as truthful terminal membership.
    TerminalActionReceipt,
    /// Preserve the generation while marking one derived export incomplete.
    ExportIncomplete,
    /// Abort only after the private host classifier verifies an invariant.
    FailRun,
}

/// Closed issue scope used by authored threshold matching.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamingIssueScopeKind {
    /// Run-wide diagnostic scope.
    Run,
    /// Immutable partition scope.
    Partition,
    /// Stable record scope.
    Record,
    /// Stable session scope.
    Session,
    /// Stable action scope.
    Action,
    /// Derived exporter scope.
    Export,
}

/// Deterministic order facts attached to one issue.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamingIssueOrderKey {
    /// Exact input domain for partition, record, and session facts.
    pub input_domain: Option<StreamingInputDomainIdentity>,
    /// Stable source position for input-scoped facts.
    pub source_position: Option<SourcePosition>,
    /// Dense global sequence for action-scoped facts.
    pub global_sequence: Option<GlobalSequence>,
    /// Host-assigned logical retry ordinal.
    pub retry_ordinal: u32,
    /// Stable scope-specific final tie breaker.
    pub scope_tiebreaker: ContentDigest,
}

impl StreamingIssueOrderKey {
    /// Construct run-local diagnostic order.
    #[must_use]
    pub const fn run(retry_ordinal: u32, scope_tiebreaker: ContentDigest) -> Self {
        Self {
            input_domain: None,
            source_position: None,
            global_sequence: None,
            retry_ordinal,
            scope_tiebreaker,
        }
    }

    /// Construct deterministic order within one exact input domain.
    #[must_use]
    pub const fn input(
        input_domain: StreamingInputDomainIdentity,
        source_position: SourcePosition,
        retry_ordinal: u32,
        scope_tiebreaker: ContentDigest,
    ) -> Self {
        Self {
            input_domain: Some(input_domain),
            source_position: Some(source_position),
            global_sequence: None,
            retry_ordinal,
            scope_tiebreaker,
        }
    }

    /// Construct deterministic action order.
    #[must_use]
    pub const fn action(
        global_sequence: GlobalSequence,
        retry_ordinal: u32,
        scope_tiebreaker: ContentDigest,
    ) -> Self {
        Self {
            input_domain: None,
            source_position: None,
            global_sequence: Some(global_sequence),
            retry_ordinal,
            scope_tiebreaker,
        }
    }
}

/// Invalid combination of ordinary issue facts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamingIssueValidationError {
    /// The chosen order key cannot order the chosen scope.
    OrderScopeMismatch,
    /// Controlled stop is host control, not an ordinary adapter issue.
    ControlledStopIsNotOrdinary,
    /// Invariant classification is reserved for the private host classifier.
    InvariantIsHostOwned,
    /// The typed failure does not belong to the selected issue scope.
    FailureScopeMismatch,
    /// A supposedly closed failure exposed an invalid stable component code.
    InvalidComponentId,
}

impl fmt::Display for StreamingIssueValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "invalid streaming issue: {self:?}")
    }
}

impl std::error::Error for StreamingIssueValidationError {}

/// Move-only typed ordinary issue submitted to the host reliability owner.
///
/// Live issue authority has no Serde construction path:
///
/// ```compile_fail,E0277
/// # use aiperf_workloads::streaming::reliability::OrdinaryStreamingIssue;
/// let _: OrdinaryStreamingIssue = serde_json::from_str("{}").unwrap();
/// ```
#[derive(Debug, Eq, PartialEq)]
pub struct OrdinaryStreamingIssue {
    run: StreamRunIdentity,
    scope: StreamingIssueScope,
    class: StreamingIssueClass,
    stage: StreamingFailureStage,
    code: StreamingIssueComponentId,
    semantic_context_digest: ContentDigest,
    order: StreamingIssueOrderKey,
    failure: OrdinaryStreamingFailure,
}

impl OrdinaryStreamingIssue {
    /// Validate explicit typed issue facts without selecting a disposition.
    ///
    /// Prefer the scope-specific constructors for new call sites. This
    /// constructor remains for the reporter-handle contract.
    pub fn new(
        run: StreamRunIdentity,
        scope: StreamingIssueScope,
        class: StreamingIssueClass,
        semantic_context_digest: ContentDigest,
        order: StreamingIssueOrderKey,
        failure: OrdinaryStreamingFailure,
    ) -> Result<Self, StreamingIssueValidationError> {
        if matches!(&failure, OrdinaryStreamingFailure::Source(error) if error.is_stopped()) {
            return Err(StreamingIssueValidationError::ControlledStopIsNotOrdinary);
        }
        if class == StreamingIssueClass::Invariant {
            return Err(StreamingIssueValidationError::InvariantIsHostOwned);
        }
        if !failure_matches_scope(&scope, &failure) {
            return Err(StreamingIssueValidationError::FailureScopeMismatch);
        }
        if !scope_order_matches(&scope, &order) {
            return Err(StreamingIssueValidationError::OrderScopeMismatch);
        }
        let stage = failure.stage();
        let code = StreamingIssueComponentId::new(failure.code())
            .map_err(|_| StreamingIssueValidationError::InvalidComponentId)?;
        Ok(Self {
            run,
            scope,
            class,
            stage,
            code,
            semantic_context_digest,
            order,
            failure,
        })
    }

    /// Construct one run-scoped diagnostic fact.
    #[allow(clippy::too_many_arguments)]
    pub fn run_diagnostic(
        run: StreamRunIdentity,
        class: StreamingIssueClass,
        semantic_context_digest: ContentDigest,
        retry_ordinal: u32,
        scope_tiebreaker: ContentDigest,
        failure: OrdinaryStreamingFailure,
    ) -> Result<Self, StreamingReliabilityError> {
        Self::new(
            run,
            StreamingIssueScope::Run,
            class,
            semantic_context_digest,
            StreamingIssueOrderKey::run(retry_ordinal, scope_tiebreaker),
            failure,
        )
        .map_err(Into::into)
    }

    /// Construct one immutable-partition-scoped fact.
    #[allow(clippy::too_many_arguments)]
    pub fn partition(
        run: StreamRunIdentity,
        input_domain: StreamingInputDomainIdentity,
        object: ImmutableObjectIdentity,
        class: StreamingIssueClass,
        semantic_context_digest: ContentDigest,
        source_position: SourcePosition,
        retry_ordinal: u32,
        scope_tiebreaker: ContentDigest,
        failure: OrdinaryStreamingFailure,
    ) -> Result<Self, StreamingReliabilityError> {
        let order = StreamingIssueOrderKey::input(
            input_domain.clone(),
            source_position,
            retry_ordinal,
            scope_tiebreaker,
        );
        Self::new(
            run,
            StreamingIssueScope::Partition {
                input_domain,
                object,
            },
            class,
            semantic_context_digest,
            order,
            failure,
        )
        .map_err(Into::into)
    }

    /// Construct one stable-record-scoped fact.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        run: StreamRunIdentity,
        input_domain: StreamingInputDomainIdentity,
        record_id: StableRecordId,
        class: StreamingIssueClass,
        semantic_context_digest: ContentDigest,
        source_position: SourcePosition,
        retry_ordinal: u32,
        scope_tiebreaker: ContentDigest,
        failure: OrdinaryStreamingFailure,
    ) -> Result<Self, StreamingReliabilityError> {
        let order = StreamingIssueOrderKey::input(
            input_domain.clone(),
            source_position,
            retry_ordinal,
            scope_tiebreaker,
        );
        Self::new(
            run,
            StreamingIssueScope::Record {
                input_domain,
                record_id,
            },
            class,
            semantic_context_digest,
            order,
            failure,
        )
        .map_err(Into::into)
    }

    /// Construct one stable-session-scoped fact.
    #[allow(clippy::too_many_arguments)]
    pub fn session(
        run: StreamRunIdentity,
        input_domain: StreamingInputDomainIdentity,
        session_key: StableSessionKey,
        class: StreamingIssueClass,
        semantic_context_digest: ContentDigest,
        source_position: SourcePosition,
        retry_ordinal: u32,
        scope_tiebreaker: ContentDigest,
        failure: OrdinaryStreamingFailure,
    ) -> Result<Self, StreamingReliabilityError> {
        let order = StreamingIssueOrderKey::input(
            input_domain.clone(),
            source_position,
            retry_ordinal,
            scope_tiebreaker,
        );
        Self::new(
            run,
            StreamingIssueScope::Session {
                input_domain,
                session_key,
            },
            class,
            semantic_context_digest,
            order,
            failure,
        )
        .map_err(Into::into)
    }

    /// Construct one stable-action-scoped fact.
    #[allow(clippy::too_many_arguments)]
    pub fn action(
        run: StreamRunIdentity,
        action_id: StableActionId,
        class: StreamingIssueClass,
        semantic_context_digest: ContentDigest,
        global_sequence: GlobalSequence,
        retry_ordinal: u32,
        scope_tiebreaker: ContentDigest,
        failure: OrdinaryStreamingFailure,
    ) -> Result<Self, StreamingReliabilityError> {
        Self::new(
            run,
            StreamingIssueScope::Action { action_id },
            class,
            semantic_context_digest,
            StreamingIssueOrderKey::action(global_sequence, retry_ordinal, scope_tiebreaker),
            failure,
        )
        .map_err(Into::into)
    }

    /// Construct one full-generation exporter-scoped fact.
    #[allow(clippy::too_many_arguments)]
    pub fn export(
        run: StreamRunIdentity,
        exporter_id: StreamingIssueComponentId,
        class: StreamingIssueClass,
        semantic_context_digest: ContentDigest,
        retry_ordinal: u32,
        scope_tiebreaker: ContentDigest,
        failure: OrdinaryStreamingFailure,
    ) -> Result<Self, StreamingReliabilityError> {
        Self::new(
            run,
            StreamingIssueScope::Export { exporter_id },
            class,
            semantic_context_digest,
            StreamingIssueOrderKey::run(retry_ordinal, scope_tiebreaker),
            failure,
        )
        .map_err(Into::into)
    }

    /// Borrow the logical run identity.
    #[must_use]
    pub const fn run(&self) -> &StreamRunIdentity {
        &self.run
    }

    /// Borrow the typed issue scope.
    #[must_use]
    pub const fn scope(&self) -> &StreamingIssueScope {
        &self.scope
    }

    /// Return the submitted reliability class.
    #[must_use]
    pub const fn class(&self) -> StreamingIssueClass {
        self.class
    }

    /// Return the stable failure stage.
    #[must_use]
    pub const fn stage(&self) -> StreamingFailureStage {
        self.stage
    }

    /// Borrow the checked stable failure code.
    #[must_use]
    pub const fn code(&self) -> &StreamingIssueComponentId {
        &self.code
    }

    /// Borrow the semantic context digest.
    #[must_use]
    pub const fn semantic_context_digest(&self) -> &ContentDigest {
        &self.semantic_context_digest
    }

    /// Borrow the deterministic order key.
    #[must_use]
    pub const fn order(&self) -> &StreamingIssueOrderKey {
        &self.order
    }

    /// Borrow the original closed typed failure.
    #[must_use]
    pub const fn failure(&self) -> &OrdinaryStreamingFailure {
        &self.failure
    }

    /// Return the deterministic v2 identity of this ordinary fact.
    ///
    /// This fixed-size digest is not a disposition or terminal authority.
    #[must_use]
    pub fn issue_id(&self) -> ContentDigest {
        issue_id(self, None)
    }
}

fn failure_matches_scope(scope: &StreamingIssueScope, failure: &OrdinaryStreamingFailure) -> bool {
    match (scope, failure) {
        (StreamingIssueScope::Run, _) => true,
        (StreamingIssueScope::Partition { .. }, OrdinaryStreamingFailure::Source(_))
        | (StreamingIssueScope::Record { .. }, OrdinaryStreamingFailure::Format(_))
        | (StreamingIssueScope::Session { .. }, OrdinaryStreamingFailure::Session(_))
        | (StreamingIssueScope::Action { .. }, OrdinaryStreamingFailure::Action(_)) => true,
        (
            StreamingIssueScope::Partition { .. }
            | StreamingIssueScope::Record { .. }
            | StreamingIssueScope::Session { .. }
            | StreamingIssueScope::Action { .. }
            | StreamingIssueScope::Export { .. },
            OrdinaryStreamingFailure::Source(_)
            | OrdinaryStreamingFailure::Format(_)
            | OrdinaryStreamingFailure::Session(_)
            | OrdinaryStreamingFailure::Action(_),
        ) => false,
    }
}

fn scope_order_matches(scope: &StreamingIssueScope, order: &StreamingIssueOrderKey) -> bool {
    match scope {
        StreamingIssueScope::Run | StreamingIssueScope::Export { .. } => {
            order.input_domain.is_none()
                && order.source_position.is_none()
                && order.global_sequence.is_none()
        }
        StreamingIssueScope::Partition { input_domain, .. }
        | StreamingIssueScope::Record { input_domain, .. }
        | StreamingIssueScope::Session { input_domain, .. } => {
            order.input_domain.as_ref() == Some(input_domain)
                && order.source_position.is_some()
                && order.global_sequence.is_none()
        }
        StreamingIssueScope::Action { .. } => {
            order.input_domain.is_none()
                && order.source_position.is_none()
                && order.global_sequence.is_some()
        }
    }
}

/// Frozen threshold rule checked before any source polling.
#[derive(Debug, Eq, PartialEq, Serialize)]
pub struct StreamingIssueThresholdRule {
    rule_id: StreamingIssueComponentId,
    scope: StreamingIssueScopeKind,
    class: StreamingIssueClass,
    code: Option<StreamingIssueComponentId>,
    retry_limit: u32,
    exhausted_disposition: StreamingIssueDisposition,
    admission_fence_count: Option<NonZeroU64>,
}

impl StreamingIssueThresholdRule {
    /// Construct one checked exact-code or wildcard threshold rule.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rule_id: StreamingIssueComponentId,
        scope: StreamingIssueScopeKind,
        class: StreamingIssueClass,
        code: Option<StreamingIssueComponentId>,
        retry_limit: u32,
        exhausted_disposition: StreamingIssueDisposition,
        admission_fence_count: Option<NonZeroU64>,
    ) -> Result<Self, StreamingReliabilityError> {
        if !is_allowed_authored_disposition(scope, class, exhausted_disposition) {
            return Err(StreamingReliabilityError::IllegalDisposition);
        }
        Ok(Self {
            rule_id,
            scope,
            class,
            code,
            retry_limit,
            exhausted_disposition,
            admission_fence_count,
        })
    }

    /// Borrow the stable rule identity.
    #[must_use]
    pub const fn rule_id(&self) -> &StreamingIssueComponentId {
        &self.rule_id
    }

    /// Return the matched scope kind.
    #[must_use]
    pub const fn scope(&self) -> StreamingIssueScopeKind {
        self.scope
    }

    /// Return the matched reliability class.
    #[must_use]
    pub const fn class(&self) -> StreamingIssueClass {
        self.class
    }

    /// Borrow the exact code, or return `None` for the wildcard.
    #[must_use]
    pub const fn code(&self) -> Option<&StreamingIssueComponentId> {
        self.code.as_ref()
    }

    /// Return the number of matching failures allowed to retry.
    #[must_use]
    pub const fn retry_limit(&self) -> u32 {
        self.retry_limit
    }

    /// Return the checked disposition after retry exhaustion.
    #[must_use]
    pub const fn exhausted_disposition(&self) -> StreamingIssueDisposition {
        self.exhausted_disposition
    }

    /// Return the optional matching-count admission fence.
    #[must_use]
    pub const fn admission_fence_count(&self) -> Option<NonZeroU64> {
        self.admission_fence_count
    }
}

/// Prepared deterministic issue policy with canonical identity.
#[derive(Debug)]
pub struct PreparedStreamingIssuePolicy {
    digest: ContentDigest,
    rules: Box<[StreamingIssueThresholdRule]>,
}

impl PreparedStreamingIssuePolicy {
    /// Validate, canonicalize, and digest one authored rule set.
    pub fn new(
        rules: impl IntoIterator<Item = StreamingIssueThresholdRule>,
    ) -> Result<Self, StreamingReliabilityError> {
        let mut rules: Vec<_> = rules.into_iter().collect();
        let mut rule_ids = BTreeSet::new();
        let mut exact_keys = BTreeSet::new();
        let mut wildcard_keys = BTreeSet::new();

        for rule in &rules {
            if !rule_ids.insert(rule.rule_id.clone()) {
                return Err(StreamingReliabilityError::AmbiguousPolicyRule);
            }
            let scope_class = (rule.scope, rule.class);
            match &rule.code {
                Some(code) => {
                    if !exact_keys.insert((rule.scope, rule.class, code.clone())) {
                        return Err(StreamingReliabilityError::AmbiguousPolicyRule);
                    }
                }
                None => {
                    if !wildcard_keys.insert(scope_class) {
                        return Err(StreamingReliabilityError::AmbiguousPolicyRule);
                    }
                }
            }
        }
        if exact_keys
            .iter()
            .any(|(scope, class, _)| !wildcard_keys.contains(&(*scope, *class)))
        {
            return Err(StreamingReliabilityError::MissingPolicyRule);
        }

        rules.sort_by(canonical_rule_order);
        let digest = policy_digest(&rules);
        Ok(Self {
            digest,
            rules: rules.into_boxed_slice(),
        })
    }

    /// Borrow the canonical frozen policy digest.
    #[must_use]
    pub const fn digest(&self) -> &ContentDigest {
        &self.digest
    }

    /// Borrow the frozen rules in canonical order.
    #[must_use]
    pub const fn rules(&self) -> &[StreamingIssueThresholdRule] {
        &self.rules
    }

    /// Return the checked exact-code rule, falling back to the sole wildcard.
    pub fn rule_for(
        &self,
        issue: &OrdinaryStreamingIssue,
    ) -> Result<&StreamingIssueThresholdRule, StreamingReliabilityError> {
        let scope = issue.scope.kind();
        let class = issue.class;
        self.rules
            .iter()
            .find(|rule| {
                rule.scope == scope
                    && rule.class == class
                    && rule.code.as_ref() == Some(&issue.code)
            })
            .or_else(|| {
                self.rules
                    .iter()
                    .find(|rule| rule.scope == scope && rule.class == class && rule.code.is_none())
            })
            .ok_or(StreamingReliabilityError::MissingPolicyRule)
    }
}

fn canonical_rule_order(
    left: &StreamingIssueThresholdRule,
    right: &StreamingIssueThresholdRule,
) -> Ordering {
    left.scope
        .cmp(&right.scope)
        .then_with(|| left.class.cmp(&right.class))
        .then_with(|| match (left.code.is_some(), right.code.is_some()) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            _ => Ordering::Equal,
        })
        .then_with(|| left.code.cmp(&right.code))
        .then_with(|| left.rule_id.cmp(&right.rule_id))
}

fn is_allowed_authored_disposition(
    scope: StreamingIssueScopeKind,
    class: StreamingIssueClass,
    disposition: StreamingIssueDisposition,
) -> bool {
    match (scope, class, disposition) {
        (_, StreamingIssueClass::Invariant, _) => false,
        (StreamingIssueScopeKind::Run, _, _) => false,
        (
            StreamingIssueScopeKind::Partition,
            StreamingIssueClass::Retryable
            | StreamingIssueClass::Permanent
            | StreamingIssueClass::Capacity,
            StreamingIssueDisposition::Retry
            | StreamingIssueDisposition::Backpressure
            | StreamingIssueDisposition::Hole,
        ) => true,
        (
            StreamingIssueScopeKind::Record | StreamingIssueScopeKind::Session,
            StreamingIssueClass::Retryable
            | StreamingIssueClass::Permanent
            | StreamingIssueClass::Capacity,
            StreamingIssueDisposition::Retry
            | StreamingIssueDisposition::Backpressure
            | StreamingIssueDisposition::Quarantine,
        ) => true,
        (
            StreamingIssueScopeKind::Action,
            StreamingIssueClass::Retryable
            | StreamingIssueClass::Permanent
            | StreamingIssueClass::Capacity,
            StreamingIssueDisposition::Retry
            | StreamingIssueDisposition::Backpressure
            | StreamingIssueDisposition::TerminalActionReceipt,
        ) => true,
        (
            StreamingIssueScopeKind::Export,
            StreamingIssueClass::Retryable
            | StreamingIssueClass::Permanent
            | StreamingIssueClass::Capacity,
            StreamingIssueDisposition::Retry
            | StreamingIssueDisposition::Backpressure
            | StreamingIssueDisposition::ExportIncomplete,
        ) => true,
        (
            StreamingIssueScopeKind::Partition
            | StreamingIssueScopeKind::Record
            | StreamingIssueScopeKind::Session
            | StreamingIssueScopeKind::Action
            | StreamingIssueScopeKind::Export,
            StreamingIssueClass::Retryable
            | StreamingIssueClass::Permanent
            | StreamingIssueClass::Capacity,
            StreamingIssueDisposition::Quarantine
            | StreamingIssueDisposition::Hole
            | StreamingIssueDisposition::Continue
            | StreamingIssueDisposition::TerminalActionReceipt
            | StreamingIssueDisposition::ExportIncomplete
            | StreamingIssueDisposition::FailRun,
        ) => false,
    }
}

/// Private-field live policy decision; only this module can construct it.
///
/// ```compile_fail,E0451
/// # use aiperf_workloads::streaming::reliability::{
/// #     StreamingIssueDecision, StreamingIssueDisposition,
/// # };
/// let _ = StreamingIssueDecision {
///     disposition: StreamingIssueDisposition::FailRun,
///     rule: todo!(),
///     needs_admission_fence: false,
/// };
/// ```
#[derive(Debug, Eq, PartialEq)]
pub struct StreamingIssueDecision {
    disposition: StreamingIssueDisposition,
    rule: StreamingIssueThresholdRule,
    needs_admission_fence: bool,
}

/// Deterministic threshold evidence embedded in one persisted receipt.
#[derive(Debug, Eq, PartialEq, Serialize)]
pub struct StreamingIssueThresholdReceipt {
    policy_digest: ContentDigest,
    rule_id: StreamingIssueComponentId,
    prior_matching_count: u64,
    resulting_matching_count: u64,
    retry_ordinal: u32,
    is_exhausted: bool,
}

/// Serialize-only persisted issue receipt, separate from live authority.
///
/// ```compile_fail,E0277
/// # use aiperf_workloads::streaming::reliability::PersistedStreamingIssueReceipt;
/// let _: PersistedStreamingIssueReceipt = serde_json::from_str("{}").unwrap();
/// ```
#[derive(Debug, Eq, PartialEq, Serialize)]
pub struct PersistedStreamingIssueReceipt {
    wire_version: u32,
    issue_id: ContentDigest,
    run: StreamRunIdentity,
    scope: StreamingIssueScope,
    class: StreamingIssueClass,
    stage: StreamingFailureStage,
    code: StreamingIssueComponentId,
    semantic_context_digest: ContentDigest,
    order: StreamingIssueOrderKey,
    terminal_invariant: Option<StreamingTerminalInvariant>,
    disposition: StreamingIssueDisposition,
    threshold: StreamingIssueThresholdReceipt,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PersistedStreamingIssueReceiptWire {
    wire_version: u32,
    issue_id: ContentDigest,
    run: StreamRunIdentity,
    scope: StreamingIssueScope,
    class: StreamingIssueClass,
    stage: StreamingFailureStage,
    code: StreamingIssueComponentId,
    semantic_context_digest: ContentDigest,
    order: StreamingIssueOrderKey,
    terminal_invariant: Option<StreamingTerminalInvariant>,
    disposition: StreamingIssueDisposition,
    threshold: StreamingIssueThresholdReceiptWire,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamingIssueThresholdReceiptWire {
    policy_digest: ContentDigest,
    rule_id: StreamingIssueComponentId,
    prior_matching_count: u64,
    resulting_matching_count: u64,
    retry_ordinal: u32,
    is_exhausted: bool,
}

impl From<StreamingIssueThresholdReceiptWire> for StreamingIssueThresholdReceipt {
    fn from(wire: StreamingIssueThresholdReceiptWire) -> Self {
        Self {
            policy_digest: wire.policy_digest,
            rule_id: wire.rule_id,
            prior_matching_count: wire.prior_matching_count,
            resulting_matching_count: wire.resulting_matching_count,
            retry_ordinal: wire.retry_ordinal,
            is_exhausted: wire.is_exhausted,
        }
    }
}

impl From<PersistedStreamingIssueReceiptWire> for PersistedStreamingIssueReceipt {
    fn from(wire: PersistedStreamingIssueReceiptWire) -> Self {
        Self {
            wire_version: wire.wire_version,
            issue_id: wire.issue_id,
            run: wire.run,
            scope: wire.scope,
            class: wire.class,
            stage: wire.stage,
            code: wire.code,
            semantic_context_digest: wire.semantic_context_digest,
            order: wire.order,
            terminal_invariant: wire.terminal_invariant,
            disposition: wire.disposition,
            threshold: wire.threshold.into(),
        }
    }
}

const ISSUE_RECEIPT_WIRE_VERSION: u32 = 2;

/// The fixed-size facts a retained receipt answers without decoding.
///
/// Every field is `Copy` and inline, so the compact receipt owns exactly one
/// heap allocation: its canonical strict-v2 encoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CompactIssueReceiptFacts {
    issue_id: ContentDigest,
    disposition: StreamingIssueDisposition,
    scope_kind: StreamingIssueScopeKind,
    action_id: Option<StableActionId>,
    global_sequence: Option<GlobalSequence>,
}

impl CompactIssueReceiptFacts {
    fn from_receipt(receipt: &PersistedStreamingIssueReceipt) -> Self {
        Self {
            issue_id: receipt.issue_id,
            disposition: receipt.disposition,
            scope_kind: receipt.scope.kind(),
            action_id: receipt.scope.action_id(),
            global_sequence: receipt.order.global_sequence,
        }
    }
}

/// Move-only detailed receipt retaining only its canonical bytes.
///
/// The receipt retains the exact strict-v2 encoding and a fixed-size block of
/// `Copy` facts; the parsed data-transfer object is materialized on demand
/// under its own lease through [`Self::materialize_parsed`] and is never
/// retained. The encoded bytes and their exact charge are inseparable.
pub struct BudgetOwnedStreamingIssueReceipt {
    facts: CompactIssueReceiptFacts,
    encoded: BudgetedBytes,
}

impl BudgetOwnedStreamingIssueReceipt {
    /// Borrow the exact strict-v2 wire bytes.
    #[must_use]
    pub fn encoded_bytes(&self) -> &[u8] {
        self.encoded.as_bytes()
    }

    /// Return the exact encoded allocation charge.
    ///
    /// This is the receipt's complete retained heap charge; no further parsed
    /// allocation is held.
    #[must_use]
    pub fn encoded_charge_bytes(&self) -> usize {
        self.encoded.charged_bytes()
    }

    /// Return the deterministic issue identity retained by this receipt.
    #[must_use]
    pub const fn issue_id(&self) -> ContentDigest {
        self.facts.issue_id
    }

    /// Return the checked disposition retained by this receipt.
    #[must_use]
    pub const fn disposition(&self) -> StreamingIssueDisposition {
        self.facts.disposition
    }

    /// Return the checked scope kind retained by this receipt.
    #[must_use]
    pub const fn scope_kind(&self) -> StreamingIssueScopeKind {
        self.facts.scope_kind
    }

    /// Return the retained action identity, when this receipt is action-scoped.
    #[must_use]
    pub const fn action_id(&self) -> Option<StableActionId> {
        self.facts.action_id
    }

    /// Return the retained dense action sequence, when one was ordered.
    #[must_use]
    pub const fn global_sequence(&self) -> Option<GlobalSequence> {
        self.facts.global_sequence
    }

    /// Materialize the parsed receipt on demand under its own exact lease.
    ///
    /// Capacity is acquired for the proven bound
    /// `size_of::<PersistedStreamingIssueReceipt>() + encoded.len()` — every
    /// `String` in the parsed value is a substring of the encoding, so that sum
    /// cannot be exceeded — and is then shrunk synchronously to the exact
    /// retained charge. The decoded identity is revalidated against the
    /// retained compact facts, so a materialized value cannot diverge from the
    /// bytes.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingReliabilityError::StateBudget`] when capacity is
    /// unavailable and [`StreamingReliabilityError::CorruptCheckpointState`]
    /// when the retained bytes do not strictly decode to the retained identity.
    pub fn materialize_parsed(
        &self,
        budget: &StreamingResourceBudget,
    ) -> Result<BudgetOwnedParsedIssueReceipt, StreamingReliabilityError> {
        let bound_bytes = super::budget::checked_sum([
            size_of::<PersistedStreamingIssueReceipt>(),
            self.encoded.as_bytes().len(),
        ])
        .map_err(|_| StreamingReliabilityError::CounterOverflow)?;
        let mut lease = budget
            .try_acquire(1, bound_bytes)
            .map_err(state_budget_error)?;
        // The Serialize-only receipt has no `Deserialize`; its strict wire DTO
        // is the only decode path, so unknown fields are still rejected.
        let receipt: PersistedStreamingIssueReceipt =
            serde_json::from_slice::<PersistedStreamingIssueReceiptWire>(self.encoded.as_bytes())
                .map_err(|_| StreamingReliabilityError::CorruptCheckpointState)?
                .into();
        if receipt.issue_id != self.facts.issue_id
            || receipt.disposition != self.facts.disposition
            || receipt.scope.kind() != self.facts.scope_kind
        {
            return Err(StreamingReliabilityError::CorruptCheckpointState);
        }
        let exact_bytes = parsed_receipt_bytes(&receipt)
            .map_err(|_| StreamingReliabilityError::CounterOverflow)?;
        lease
            .shrink_to(1, exact_bytes)
            .map_err(|_| StreamingReliabilityError::CorruptCheckpointState)?;
        Ok(BudgetOwnedParsedIssueReceipt { receipt, lease })
    }
}

impl fmt::Debug for BudgetOwnedStreamingIssueReceipt {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BudgetOwnedStreamingIssueReceipt")
            .field("issue_id", &self.facts.issue_id)
            .field("encoded_charge_bytes", &self.encoded.charged_bytes())
            .finish_non_exhaustive()
    }
}

/// A parsed receipt materialized on demand, inseparable from its exact lease.
pub struct BudgetOwnedParsedIssueReceipt {
    receipt: PersistedStreamingIssueReceipt,
    lease: BudgetLease,
}

impl BudgetOwnedParsedIssueReceipt {
    /// Borrow the strictly decoded receipt.
    #[must_use]
    pub const fn receipt(&self) -> &PersistedStreamingIssueReceipt {
        &self.receipt
    }

    /// Return the exact parsed allocation charge.
    #[must_use]
    pub fn charged_bytes(&self) -> usize {
        self.lease.charged_bytes()
    }
}

impl fmt::Debug for BudgetOwnedParsedIssueReceipt {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BudgetOwnedParsedIssueReceipt")
            .field("issue_id", &self.receipt.issue_id)
            .field("charged_bytes", &self.lease.charged_bytes())
            .finish_non_exhaustive()
    }
}

/// Roots proving the detailed issues handled by one truthful checkpoint cut.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct HandledIssueCut {
    receipt_root: ContentDigest,
    input_frontier_root: ContentDigest,
    quarantine_tombstone_root: ContentDigest,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HandledIssueCutWire {
    receipt_root: ContentDigest,
    input_frontier_root: ContentDigest,
    quarantine_tombstone_root: ContentDigest,
}

/// Canonical hash domain for the retained session-quarantine tombstone root.
const QUARANTINE_TOMBSTONE_ROOT_DOMAIN: &[u8] = b"aiperf.streaming.quarantine-tombstone-root.v1";

impl HandledIssueCut {
    /// Construct the canonical cut containing no handled issues.
    #[must_use]
    pub fn empty() -> Self {
        Self::checked(
            empty_root(b"aiperf.streaming.issue-receipt-root.v1"),
            empty_root(b"aiperf.streaming.issue-input-frontier-root.v1"),
            empty_root(QUARANTINE_TOMBSTONE_ROOT_DOMAIN),
        )
    }

    fn checked(
        receipt_root: ContentDigest,
        input_frontier_root: ContentDigest,
        quarantine_tombstone_root: ContentDigest,
    ) -> Self {
        Self {
            receipt_root,
            input_frontier_root,
            quarantine_tombstone_root,
        }
    }

    /// Borrow the detailed receipt membership root.
    #[must_use]
    pub const fn receipt_root(&self) -> &ContentDigest {
        &self.receipt_root
    }
}

impl<'de> Deserialize<'de> for HandledIssueCut {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = HandledIssueCutWire::deserialize(deserializer)?;
        Ok(Self::checked(
            wire.receipt_root,
            wire.input_frontier_root,
            wire.quarantine_tombstone_root,
        ))
    }
}

fn empty_root(domain: &'static [u8]) -> ContentDigest {
    let mut hasher = blake3::Hasher::new();
    update_hash_field(&mut hasher, domain);
    ContentDigest::from_bytes(*hasher.finalize().as_bytes())
}

/// Fixed-size non-authoritative outcome returned after host classification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingIssueOutcome {
    issue_id: ContentDigest,
    disposition: StreamingIssueDisposition,
    needs_admission_fence: bool,
}

impl StreamingIssueOutcome {
    /// Return the deterministic issue identity.
    #[must_use]
    pub const fn issue_id(self) -> ContentDigest {
        self.issue_id
    }

    /// Return the host-selected disposition.
    #[must_use]
    pub const fn disposition(self) -> StreamingIssueDisposition {
        self.disposition
    }

    /// Return whether frozen policy requires an admission fence.
    #[must_use]
    pub const fn needs_admission_fence(self) -> bool {
        self.needs_admission_fence
    }
}

/// Counter domain whose matching threshold state advances deterministically.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(
    tag = "domain",
    content = "identity",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum StreamingIssueCounterDomain {
    /// Run-local diagnostic counters.
    Run,
    /// Counters local to one exact stream/source identity.
    Input(StreamingInputDomainIdentity),
    /// The dense run-local action sequence.
    Action,
    /// One exporter's derived-sink trials.
    Export {
        /// Stable exporter identity.
        exporter_id: StreamingIssueComponentId,
    },
}

/// Exact deterministic threshold counter key.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamingIssueCounterKey {
    domain: StreamingIssueCounterDomain,
    rule_id: StreamingIssueComponentId,
}

impl StreamingIssueCounterKey {
    /// Borrow the deterministic counter domain.
    #[must_use]
    pub const fn domain(&self) -> &StreamingIssueCounterDomain {
        &self.domain
    }

    /// Borrow the stable rule identity.
    #[must_use]
    pub const fn rule_id(&self) -> &StreamingIssueComponentId {
        &self.rule_id
    }
}

/// Borrowed read-only threshold counter view.
///
/// The view borrows budget-owned counter entries, so its trait implementations
/// are written by hand over the observable counts rather than derived.
pub struct StreamingIssueCounterView<'a> {
    counters: Option<&'a BTreeMap<StreamingIssueCounterKey, RetainedCounter>>,
}

impl<'a> StreamingIssueCounterView<'a> {
    /// Return the matching count for one exact key.
    #[must_use]
    pub fn get(&self, key: &StreamingIssueCounterKey) -> Option<u64> {
        self.counters?.get(key).map(|counter| counter.count)
    }

    /// Iterate over counters in canonical key order.
    pub fn iter(&self) -> impl Iterator<Item = (&'a StreamingIssueCounterKey, u64)> {
        self.counters
            .into_iter()
            .flat_map(|counters| counters.iter().map(|(key, counter)| (key, counter.count)))
    }
}

impl Clone for StreamingIssueCounterView<'_> {
    fn clone(&self) -> Self {
        *self
    }
}

impl Copy for StreamingIssueCounterView<'_> {}

impl std::fmt::Debug for StreamingIssueCounterView<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl PartialEq for StreamingIssueCounterView<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

impl Eq for StreamingIssueCounterView<'_> {}

/// Fixed-size aggregate issue summary.
///
/// The derived `Default` is exactly [`StreamingIssueSummary::empty`]: no
/// retained observation, no fence.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamingIssueSummary {
    /// Total retained issue observations.
    pub total: u64,
    /// Counts grouped by exact scope.
    pub by_scope: BTreeMap<StreamingIssueScopeKind, u64>,
    /// Counts grouped by reliability class.
    pub by_class: BTreeMap<StreamingIssueClass, u64>,
    /// Counts grouped by host disposition.
    pub by_disposition: BTreeMap<StreamingIssueDisposition, u64>,
    /// Whether issue policy fenced new admission.
    pub is_admission_fenced: bool,
}

impl StreamingIssueSummary {
    /// Build a summary with no retained observation and no fence.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            total: 0,
            by_scope: BTreeMap::new(),
            by_class: BTreeMap::new(),
            by_disposition: BTreeMap::new(),
            is_admission_fenced: false,
        }
    }

    /// Fold another shard's summary.
    ///
    /// Counts sum per key; `is_admission_fenced` is a logical OR, because a
    /// fence anywhere means the run fenced. Associative and commutative, so any
    /// reduce order agrees.
    pub fn merge(&mut self, other: &Self) {
        self.total = self.total.saturating_add(other.total);
        for (scope, count) in &other.by_scope {
            *self.by_scope.entry(*scope).or_default() += count;
        }
        for (class, count) in &other.by_class {
            *self.by_class.entry(*class).or_default() += count;
        }
        for (disposition, count) in &other.by_disposition {
            *self.by_disposition.entry(*disposition).or_default() += count;
        }
        self.is_admission_fenced |= other.is_admission_fenced;
    }
}

/// Closed reliability policy and authority failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StreamingReliabilityError {
    /// A stable component identifier is malformed.
    InvalidComponentId,
    /// An issue scope and deterministic order do not match.
    InvalidScopeOrder,
    /// Restored policy identity does not match the frozen policy.
    PolicyDigestMismatch,
    /// A deterministic threshold counter would overflow.
    CounterOverflow,
    /// An authored or computed disposition is illegal for its facts.
    IllegalDisposition,
    /// Ordinary policy attempted to mint fail-run authority.
    IllegalFailRun,
    /// Ordinary facts attempted to mint invariant authority.
    IllegalTerminalInvariant,
    /// Facts name a different logical run.
    ForeignRun,
    /// Bounded reliability state is unavailable.
    StateBudget(StateBudgetFailureCode),
    /// Strict persisted state is corrupt.
    CorruptCheckpointState,
    /// Multiple rules can author the same match.
    AmbiguousPolicyRule,
    /// An exact rule lacks its deterministic wildcard fallback.
    MissingPolicyRule,
    /// Ordered issue evidence is not contiguous.
    NonContiguousIssueFrontier,
    /// Action membership does not match retained terminal evidence.
    InvalidActionTerminalMembership,
    /// Frozen action inventory cannot prove the requested dense prefix.
    IncompleteActionInventory,
    /// Detailed reporter state is not available in this pure policy slice.
    ReliabilityStateUnavailable,
    /// The requested quarantine issue is not a retained quarantine receipt.
    QuarantineReceiptUnavailable,
    /// A prepared tombstone view no longer matches the session owner's view.
    StaleQuarantineTombstoneView,
    /// Tombstone payload or view metadata could not obtain exact capacity.
    QuarantineInstallBudget(StateBudgetFailureCode),
    /// Export receipt names a different logical run.
    ExportReceiptRunMismatch,
    /// Export receipt names a different full checkpoint generation.
    ExportReceiptGenerationMismatch,
    /// Export receipt names a different derived sink.
    ExportReceiptSinkMismatch,
    /// Export receipt names a different dense trial ordinal.
    ExportReceiptAttemptMismatch,
    /// Export receipt does not bind the frozen policy.
    ExportReceiptPolicyMismatch,
    /// Export receipt or embedded receipt digest/length does not match.
    ExportReceiptDigestLengthMismatch,
    /// Export receipt counter transition is not dense.
    NonContiguousExportCounter,
    /// Durable status does not make this receipt reachable.
    DerivedExportReceiptUnreachable,
    /// Status authority names a generation that is not a committed final generation.
    NonFinalGenerationAuthority,
    /// Export receipt names a stage/code pair no export failure can produce.
    ExportReceiptFailureUnrepresentable,
    /// Export receipt facts cannot reconstruct a legal ordinary issue.
    ExportReceiptClassCodeMismatch,
    /// Export receipt names a rule the frozen policy does not select.
    ExportReceiptRuleMismatch,
    /// Export receipt exhaustion disagrees with the recomputed retry limit.
    ExportReceiptExhaustionMismatch,
    /// Export receipt disposition disagrees with the recomputed policy decision.
    ExportReceiptDispositionMismatch,
    /// Export receipt encoded or parsed state could not obtain exact capacity.
    ExportReceiptBudget(StateBudgetFailureCode),
    /// The current-trial index names a reporter token with no retained action.
    ///
    /// The ledger refuses rather than panicking so a corrupt or partially
    /// restored index is reported to its owner with every lease intact.
    CorruptActionAttemptIndex,
    /// An undecided retained action failure no longer owns its reserved issue.
    ///
    /// The retained entry is returned to the ledger before this is reported, so
    /// its reporter token stays addressable and no charge is released twice.
    MissingPendingActionIssue,
    /// Different issue content claims one stable ordered submission slot.
    ConflictingIssueSubmission,
    /// An input-scoped fact carries no deterministic source position.
    MissingInputSourcePosition,
    /// The reporter owner has terminally closed its adapter endpoint.
    ReporterClosed,
    /// A restored action frontier crosses sequences no retained gap-closure
    /// proof covers.
    UnprovenActionGapClosure,
    /// A retained or restored gap-closure proof disagrees with the exact
    /// coverage recomputed from retained terminal membership.
    ForgedActionGapClosure,
}

impl fmt::Display for StreamingReliabilityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "streaming reliability error: {self:?}")
    }
}

impl std::error::Error for StreamingReliabilityError {}

impl From<StreamingIssueValidationError> for StreamingReliabilityError {
    fn from(error: StreamingIssueValidationError) -> Self {
        match error {
            StreamingIssueValidationError::OrderScopeMismatch => Self::InvalidScopeOrder,
            StreamingIssueValidationError::ControlledStopIsNotOrdinary => Self::IllegalDisposition,
            StreamingIssueValidationError::InvariantIsHostOwned => Self::IllegalTerminalInvariant,
            StreamingIssueValidationError::FailureScopeMismatch => Self::IllegalDisposition,
            StreamingIssueValidationError::InvalidComponentId => Self::InvalidComponentId,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CheckedActionSequenceOutcome {
    Succeeded,
    Failed { issue_id: ContentDigest },
}

#[derive(Debug)]
// The frozen inventory is borrowed only while the proof is minted, so the
// reporter cannot reconsult it after a restart. The coverage digest is the
// ledger-recomputable half of the proof: it binds the exact terminal membership
// the reporter held when the inventory accounted for the gap.
struct SealedActionGapClosureProof {
    membership_root: ContentDigest,
    coverage_digest: ContentDigest,
    lease: BudgetLease,
}

/// Opaque checked terminal action fact minted from a sealed borrowed view.
#[allow(dead_code)]
#[derive(Debug)]
pub struct CheckedActionTerminalFact {
    run: StreamRunIdentity,
    action_id: StableActionId,
    sequence: GlobalSequence,
    outcome: CheckedActionSequenceOutcome,
    membership_digest: ContentDigest,
    lease: BudgetLease,
}

/// Move-only token for a failed action retained without frontier advancement.
#[derive(Debug)]
pub struct QueuedActionFailure {
    reporter_token: u64,
}

/// Checked retry branch that carries no terminal identity.
///
/// ```compile_fail,E0277
/// # use aiperf_workloads::streaming::reliability::{
/// #     PreparedActionFailureIdentity, PreparedActionRetry,
/// # };
/// # fn cannot_terminalize(retry: PreparedActionRetry) {
/// let _: PreparedActionFailureIdentity = retry.into();
/// # }
/// ```
#[derive(Debug)]
pub struct PreparedActionRetry {
    retry_ordinal: u32,
}

impl PreparedActionRetry {
    /// Return the checked logical retry ordinal.
    #[must_use]
    pub const fn retry_ordinal(&self) -> u32 {
        self.retry_ordinal
    }
}

/// Checked backpressure branch that carries no terminal identity.
///
/// ```compile_fail,E0277
/// # use aiperf_workloads::streaming::reliability::{
/// #     PreparedActionBackpressure, PreparedActionFailureIdentity,
/// # };
/// # fn cannot_terminalize(backpressure: PreparedActionBackpressure) {
/// let _: PreparedActionFailureIdentity = backpressure.into();
/// # }
/// ```
#[derive(Debug)]
pub struct PreparedActionBackpressure {
    needs_admission_fence: bool,
}

impl PreparedActionBackpressure {
    /// Return whether frozen policy requires an admission fence.
    #[must_use]
    pub const fn needs_admission_fence(&self) -> bool {
        self.needs_admission_fence
    }
}

/// The only checked state that can authorize failed terminal action membership.
#[derive(Debug)]
pub struct PreparedActionFailureIdentity {
    run: StreamRunIdentity,
    action_id: StableActionId,
    sequence: GlobalSequence,
    issue_id: ContentDigest,
    terminal_evidence_digest: ContentDigest,
}

impl PreparedActionFailureIdentity {
    /// Borrow the logical run owning the prepared failure.
    #[must_use]
    pub const fn run(&self) -> &StreamRunIdentity {
        &self.run
    }

    /// Return the stable action identity.
    #[must_use]
    pub const fn action_id(&self) -> StableActionId {
        self.action_id
    }

    /// Return the dense action sequence.
    #[must_use]
    pub const fn sequence(&self) -> GlobalSequence {
        self.sequence
    }

    /// Return the reporter-retained issue identity.
    #[must_use]
    pub const fn issue_id(&self) -> ContentDigest {
        self.issue_id
    }

    /// Return the checked terminal trial evidence digest.
    #[must_use]
    pub const fn terminal_evidence_digest(&self) -> ContentDigest {
        self.terminal_evidence_digest
    }
}

/// Exhaustive two-phase action failure disposition.
pub enum ActionFailureDisposition {
    /// Dense predecessor evidence is not complete; poll this same token later.
    Pending(QueuedActionFailure),
    /// Retry under a checked ordinal without terminal authority.
    Retry(PreparedActionRetry),
    /// Apply bounded backpressure without terminal authority.
    Backpressure(PreparedActionBackpressure),
    /// Consume the sole branch that carries failed terminal identity.
    TerminalActionReceipt(PreparedActionFailureIdentity),
}

impl fmt::Debug for ActionFailureDisposition {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pending(_) => formatter.write_str("Pending(..)"),
            Self::Retry(value) => formatter.debug_tuple("Retry").field(value).finish(),
            Self::Backpressure(value) => {
                formatter.debug_tuple("Backpressure").field(value).finish()
            }
            Self::TerminalActionReceipt(value) => formatter
                .debug_tuple("TerminalActionReceipt")
                .field(value)
                .finish(),
        }
    }
}

/// Opaque checked proof that no action before a dense frontier is missing.
#[derive(Debug)]
pub struct CheckedNoMoreActionsBefore {
    through: GlobalSequence,
    proof: SealedActionGapClosureProof,
}

/// Ordered facts accepted by the budget-owned reporter ledger.
///
/// The acknowledgement variant is the largest by a wide margin, but boxing it
/// would add one heap allocation to every move of a wrapper whose whole purpose
/// is to carry its exact leases without a copy, so the size difference is
/// accepted deliberately.
#[allow(clippy::large_enum_variant)]
pub enum IssueSequenceUpdate {
    /// One ordinary non-action fact.
    Issue(OrdinaryStreamingIssue),
    /// Input-domain proof that no later issue can precede this position.
    NoMoreBefore {
        /// Exact input domain advanced by the producer.
        input_domain: StreamingInputDomainIdentity,
        /// Greatest source position covered by the proof.
        through: SourcePosition,
    },
    /// Reporter-minted checked action terminal membership.
    CheckedActionTerminal(CheckedActionTerminalFact),
    /// Reporter-minted dense action gap proof.
    CheckedNoMoreActionsBefore(CheckedNoMoreActionsBefore),
}

/// Fixed-size non-authoritative result of submitting one ordinary issue.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamingIssueReportStatus {
    /// The host retained the issue for ordered classification.
    Accepted,
    /// The bounded host input ledger has no current capacity.
    Backpressured,
}

/// Closed reporter-handle submission failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamingIssueReportError {
    /// The reporter has closed.
    Closed,
    /// The reporter rejected internally inconsistent typed facts.
    InvalidIssue,
}

impl fmt::Display for StreamingIssueReportError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "streaming issue reporter error: {self:?}")
    }
}

impl std::error::Error for StreamingIssueReportError {}

/// Worker-local host endpoint behind the cloneable reporter handle.
#[async_trait(?Send)]
pub trait StreamingIssueReporterEndpoint {
    /// Submit one move-only typed issue and return bounded admission status.
    async fn report(
        &self,
        issue: OrdinaryStreamingIssue,
    ) -> Result<StreamingIssueReportStatus, StreamingIssueReportError>;
}

/// Cloneable opaque injection handle for host-owned reliability reporting.
#[derive(Clone)]
pub struct StreamingIssueReporterHandle {
    inner: Rc<dyn StreamingIssueReporterEndpoint>,
}

impl StreamingIssueReporterHandle {
    /// Erase one worker-local host reporting endpoint.
    #[must_use]
    pub fn new<T>(reporter: T) -> Self
    where
        T: StreamingIssueReporterEndpoint + 'static,
    {
        Self {
            inner: Rc::new(reporter),
        }
    }

    /// Submit one typed issue without granting adapter disposition authority.
    pub async fn report(
        &self,
        issue: OrdinaryStreamingIssue,
    ) -> Result<StreamingIssueReportStatus, StreamingIssueReportError> {
        self.inner.report(issue).await
    }
}

impl fmt::Debug for StreamingIssueReporterHandle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StreamingIssueReporterHandle")
            .finish_non_exhaustive()
    }
}

/// Bytes the strict-v2 receipt encoding spends on everything except its three
/// checked component identifiers.
///
/// The encoding is a fixed JSON object: constant field names and punctuation,
/// one `u32` wire version, four `[u8; 32]` digest arrays, the fixed-width order
/// block, two `u64` counters, one `u32` retry ordinal, and the closed set of
/// scope, class, stage, disposition, and terminal-invariant tags. Every
/// contributor is bounded by the type system, so this is a proven maximum
/// rather than an authored cushion, and a new fixed-width field must raise
/// this bound to match.
const RECEIPT_ENCODING_FIXED_BOUND_BYTES: usize = 1408;

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct PendingInputKey {
    position: SourcePosition,
    scope: StreamingIssueScopeKind,
    tiebreaker: ContentDigest,
    retry_ordinal: u32,
}

struct PendingIssue {
    issue: OrdinaryStreamingIssue,
    reservation: BudgetLease,
    retained_issue_bytes: usize,
}

#[derive(Clone, Copy)]
struct ActionDecisionSnapshot {
    disposition: StreamingIssueDisposition,
    retry_ordinal: u32,
    needs_admission_fence: bool,
    issue_id: ContentDigest,
}

struct PendingActionFailure {
    reporter_token: u64,
    run: StreamRunIdentity,
    action_id: StableActionId,
    sequence: GlobalSequence,
    terminal_evidence_digest: ContentDigest,
    retry_ordinal: u32,
    issue_id: ContentDigest,
    pending: Option<PendingIssue>,
    decision: Option<ActionDecisionSnapshot>,
}

struct RetainedActionTerminal {
    fact: CheckedActionTerminalFact,
    /// Retained for its `Drop`, never read: holding the lease is what keeps the
    /// terminal's ordered-map entry paid for until the entry is removed.
    #[allow(dead_code)]
    entry_lease: BudgetLease,
}

// The lease is never read; it is retained so an accepted gap closure keeps
// paying for itself for as long as the frontier it advanced is retained.
#[allow(dead_code)]
#[derive(Debug)]
struct RetainedActionGapClosure {
    through: GlobalSequence,
    membership_root: ContentDigest,
    coverage_digest: ContentDigest,
    lease: BudgetLease,
}

const fn larger_charge(left: usize, right: usize) -> usize {
    if left > right { left } else { right }
}

// One constant charge covers both the transient prepared token and the single
// retained closure, so acceptance moves the lease without shrinking, splitting,
// or reacquiring capacity.
const ACTION_GAP_CLOSURE_CHARGE_BYTES: usize = larger_charge(
    size_of::<CheckedNoMoreActionsBefore>(),
    size_of::<RetainedActionGapClosure>(),
);

struct RetainedReceipt {
    receipt: BudgetOwnedStreamingIssueReceipt,
    outcome: StreamingIssueOutcome,
    /// Exact charge for this receipt's ordered-map entry; released on removal.
    /// Retained for its `Drop`, never read.
    #[allow(dead_code)]
    entry_lease: BudgetLease,
}

/// One input frontier and the exact lease covering its ordered-map entry.
struct RetainedInputFrontier {
    through: SourcePosition,
    /// Retained for its `Drop`, never read.
    #[allow(dead_code)]
    entry_lease: BudgetLease,
}

/// One threshold counter and the exact lease covering its ordered-map entry.
struct RetainedCounter {
    count: u64,
    /// Retained for its `Drop`, never read.
    #[allow(dead_code)]
    entry_lease: BudgetLease,
}

/// One outer pending-input domain bucket and the exact lease covering its entry.
struct RetainedDomainPending {
    pending: BTreeMap<PendingInputKey, PendingIssue>,
    /// Retained for its `Drop`, never read.
    #[allow(dead_code)]
    entry_lease: BudgetLease,
}

/// One in-flight action trial token and the lease covering its entry.
struct CurrentActionAttempt {
    reporter_token: u64,
    /// Retained for its `Drop`, never read.
    #[allow(dead_code)]
    entry_lease: BudgetLease,
}

struct QueuedHandleIssue {
    pending: PendingIssue,
    /// Requeues already spent on this exact reservation.
    ///
    /// Bounding the retry keeps a deterministic capacity failure from parking a
    /// live lease at the head of the queue forever.
    requeue_attempts: u32,
}

/// Maximum queued host submissions awaiting the next owner drain.
///
/// The ring buffer is allocated once at this exact capacity and charged once,
/// so a host that never drains cannot grow reporter residency. A full queue is
/// reported as backpressure, not as a budget failure.
const MAX_QUEUED_SUBMISSIONS: usize = 256;

/// Bounded retry budget for one requeued reserved submission.
///
/// Only capacity failures requeue, and shared-budget headroom either returns
/// within a few drains or is structurally unavailable. The bound converts that
/// deterministic case from an unbounded loop into one released reservation.
const MAX_SUBMISSION_REQUEUE_ATTEMPTS: u32 = 8;

/// Return the exact byte charge every reporter takes for its submission queue.
///
/// The ring buffer is allocated once at `MAX_QUEUED_SUBMISSIONS` and never
/// reallocates, so this is a constant of the build. It is public so budget
/// sizing outside this module can be written against the real charge rather
/// than a copied literal.
#[must_use]
pub fn submission_queue_charge_bytes() -> usize {
    MAX_QUEUED_SUBMISSIONS.saturating_mul(size_of::<QueuedHandleIssue>())
}

struct ReporterSubmissionEndpoint {
    run: StreamRunIdentity,
    budget: StreamingResourceBudget,
    /// Terminal liveness published across the shared `Rc` to every handle.
    ///
    /// Handles outlive the owner, and the owner is the sole drain authority, so
    /// a queued reservation that arrives after the owner is gone can never be
    /// classified. The flag makes that state observable instead of silently
    /// accepting facts forever.
    is_closed: Cell<bool>,
    queue: RefCell<VecDeque<QueuedHandleIssue>>,
    /// Charges the ring buffer allocated once at its constructed capacity.
    ///
    /// The queue never reallocates, so the charge stays exact for the whole
    /// endpoint lifetime. It is held in a `RefCell` because a terminal close
    /// runs behind the shared `&self` endpoint and must return this charge
    /// rather than park it until the last handle clone drops.
    queue_lease: RefCell<Option<BudgetLease>>,
}

/// Exact capacity one terminal reporter close returned to the shared budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReporterCloseAccounting {
    /// Charged items the close released.
    pub released_items: usize,
    /// Charged bytes the close released.
    pub released_bytes: usize,
}

impl ReporterSubmissionEndpoint {
    /// Terminally close the endpoint and release every endpoint-owned charge.
    ///
    /// The first call performs the transition; a later call observes an already
    /// closed endpoint, an empty queue, and a spent ring-buffer lease, so
    /// repeated close, explicit close followed by owner drop, and owner drop
    /// alone are all equivalent to one close. The caller-supplied
    /// [`StreamingResourceBudget`] is shared with other participants and is
    /// deliberately never closed here.
    fn close(&self) -> ReporterCloseAccounting {
        let was_open = !self.is_closed.replace(true);
        // The `RefMut` temporaries end with their own statements, so the leases
        // below are released with no outstanding borrow on either field.
        let drained = std::mem::take(&mut *self.queue.borrow_mut());
        let queue_lease = self.queue_lease.borrow_mut().take();
        let mut released_items = 0usize;
        let mut released_bytes = 0usize;
        for queued in &drained {
            released_items =
                released_items.saturating_add(queued.pending.reservation.charged_items());
            released_bytes =
                released_bytes.saturating_add(queued.pending.reservation.charged_bytes());
        }
        if let Some(lease) = &queue_lease {
            released_items = released_items.saturating_add(lease.charged_items());
            released_bytes = released_bytes.saturating_add(lease.charged_bytes());
        }
        // Dropping each queued reservation and the ring-buffer lease returns
        // their exact item and byte charges through `BudgetLease`'s RAII
        // release; there is no manual release path.
        drop(drained);
        drop(queue_lease);
        if was_open {
            tracing::debug!(
                released_items,
                released_bytes,
                component = "streaming_issue_ledger",
                "closed streaming issue reporter endpoint"
            );
        }
        ReporterCloseAccounting {
            released_items,
            released_bytes,
        }
    }
}

#[async_trait(?Send)]
impl StreamingIssueReporterEndpoint for ReporterSubmissionEndpoint {
    async fn report(
        &self,
        issue: OrdinaryStreamingIssue,
    ) -> Result<StreamingIssueReportStatus, StreamingIssueReportError> {
        if self.is_closed.get() {
            return Err(StreamingIssueReportError::Closed);
        }
        if issue.run != self.run || matches!(issue.scope, StreamingIssueScope::Action { .. }) {
            return Err(StreamingIssueReportError::InvalidIssue);
        }
        let pending = match reserve_pending_issue(&self.budget, issue) {
            Ok(pending) => pending,
            Err(StreamingReliabilityError::StateBudget(_)) => {
                return Ok(StreamingIssueReportStatus::Backpressured);
            }
            Err(_) => return Err(StreamingIssueReportError::InvalidIssue),
        };
        let mut queue = self.queue.borrow_mut();
        if self.is_closed.get() {
            // A close observed after the reservation must not park a charge on
            // a queue no owner can drain. Release the borrow first so the lease
            // drop runs with the queue unborrowed.
            drop(queue);
            drop(pending);
            return Err(StreamingIssueReportError::Closed);
        }
        if queue.len() == MAX_QUEUED_SUBMISSIONS {
            // Dropping `pending` releases its reservation, so a refused
            // submission costs the budget nothing.
            return Ok(StreamingIssueReportStatus::Backpressured);
        }
        queue.push_back(QueuedHandleIssue {
            pending,
            requeue_attempts: 0,
        });
        Ok(StreamingIssueReportStatus::Accepted)
    }
}

/// Budget-owned in-memory detailed issue reporter and deterministic ledger.
///
/// The owner is worker-local. Every queued fact and detailed receipt retains
/// an exact item/byte lease, while callers receive only fixed-size outcomes or
/// move-only prepared views.
pub struct BudgetOwnedStreamingIssueReporter {
    run: StreamRunIdentity,
    policy: PreparedStreamingIssuePolicy,
    budget: StreamingResourceBudget,
    submission: Rc<ReporterSubmissionEndpoint>,
    input_frontiers: BTreeMap<StreamingInputDomainIdentity, RetainedInputFrontier>,
    pending_inputs: BTreeMap<StreamingInputDomainIdentity, RetainedDomainPending>,
    pending_actions: BTreeMap<u64, PendingActionFailure>,
    current_action_attempts: BTreeMap<GlobalSequence, CurrentActionAttempt>,
    action_terminals: BTreeMap<GlobalSequence, RetainedActionTerminal>,
    action_frontier: Option<GlobalSequence>,
    action_gap_closure: Option<RetainedActionGapClosure>,
    next_reporter_token: u64,
    receipts: BTreeMap<ContentDigest, RetainedReceipt>,
    next_receipt_ordinal: u64,
    counters: BTreeMap<StreamingIssueCounterKey, RetainedCounter>,
    summary: StreamingIssueSummary,
}

impl BudgetOwnedStreamingIssueReporter {
    /// Construct one empty reporter under a frozen run, policy, and budget.
    ///
    /// Construction acquires the exact charge for the fixed-capacity submission
    /// ring buffer, so a reporter cannot exist whose queue is unbudgeted.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingReliabilityError::StateBudget`] when the budget
    /// cannot admit the submission queue.
    pub fn new(
        run: StreamRunIdentity,
        policy: PreparedStreamingIssuePolicy,
        budget: StreamingResourceBudget,
    ) -> Result<Self, StreamingReliabilityError> {
        // The deque is allocated first and charged from its own reported
        // capacity, so an over-allocating `with_capacity` cannot be undercharged.
        let queue = VecDeque::with_capacity(MAX_QUEUED_SUBMISSIONS);
        let queue_bytes = super::budget::ring_buffer_bytes::<QueuedHandleIssue>(queue.capacity())
            .map_err(|_| StreamingReliabilityError::CounterOverflow)?;
        let queue_lease = budget
            .try_acquire(1, queue_bytes)
            .map_err(state_budget_error)?;
        let submission = Rc::new(ReporterSubmissionEndpoint {
            run,
            budget: budget.clone(),
            is_closed: Cell::new(false),
            queue: RefCell::new(queue),
            queue_lease: RefCell::new(Some(queue_lease)),
        });
        Ok(Self {
            run,
            policy,
            budget,
            submission,
            input_frontiers: BTreeMap::new(),
            pending_inputs: BTreeMap::new(),
            pending_actions: BTreeMap::new(),
            current_action_attempts: BTreeMap::new(),
            action_terminals: BTreeMap::new(),
            action_frontier: None,
            action_gap_closure: None,
            next_reporter_token: 0,
            receipts: BTreeMap::new(),
            next_receipt_ordinal: 0,
            counters: BTreeMap::new(),
            summary: StreamingIssueSummary::empty(),
        })
    }

    /// Return the number of retained detailed receipts.
    #[must_use]
    pub fn retained_receipt_count(&self) -> usize {
        self.receipts.len()
    }

    /// Borrow one retained budget-owned receipt by deterministic identity.
    #[must_use]
    pub fn retained_receipt(
        &self,
        issue_id: &ContentDigest,
    ) -> Option<&BudgetOwnedStreamingIssueReceipt> {
        self.receipts.get(issue_id).map(|value| &value.receipt)
    }

    /// Return the retained prior disposition for one deterministic identity.
    ///
    /// The reserved submission path is deferred: a handle cannot classify, so
    /// its exact replay returns the prior state here rather than through
    /// [`StreamingIssueReportStatus`]. The value is byte-identical to the
    /// outcome the first submission of this identity produced, because a replay
    /// never re-enters classification.
    #[must_use]
    pub fn retained_outcome(&self, issue_id: &ContentDigest) -> Option<StreamingIssueOutcome> {
        self.receipts.get(issue_id).map(|value| value.outcome)
    }

    /// Terminally close the adapter endpoint and release its queued charges.
    ///
    /// Surviving [`StreamingIssueReporterHandle`] clones then observe
    /// [`StreamingIssueReportError::Closed`], and further owner submissions
    /// refuse with [`StreamingReliabilityError::ReporterClosed`]. Retained
    /// receipts, counters, and the summary stay readable. The operation is
    /// idempotent and is performed unconditionally by `Drop`, so a second call
    /// reports no further released capacity.
    ///
    /// This is deliberately inherent rather than a [`StreamingIssueReporter`]
    /// method: the trait must stay object safe for erased injection, and no
    /// other implementation is forced to adopt this lifecycle.
    pub fn close(&mut self) -> ReporterCloseAccounting {
        self.submission.close()
    }

    /// Return whether the adapter endpoint still admits submissions.
    #[must_use]
    pub fn is_open(&self) -> bool {
        !self.submission.is_closed.get()
    }

    fn ensure_open(&self) -> Result<(), StreamingReliabilityError> {
        if self.submission.is_closed.get() {
            return Err(StreamingReliabilityError::ReporterClosed);
        }
        Ok(())
    }

    fn drain_submission_queue(&mut self) -> Result<(), StreamingReliabilityError> {
        self.ensure_open()?;
        loop {
            // The `RefMut` temporary ends with this statement, so nothing below
            // runs while the shared queue is borrowed.
            let queued = self.submission.queue.borrow_mut().pop_front();
            let Some(queued) = queued else {
                return Ok(());
            };
            let issue_id = queued.pending.issue.issue_id();
            match self.resolve_issue_identity(&issue_id) {
                IssueIdentityResolution::RetainedOutcome(outcome) => {
                    // Exact replay of an already-classified identity. The prior
                    // state stands unchanged and is readable through
                    // `retained_outcome`; dropping the duplicate reservation
                    // returns its exact charge through `BudgetLease`.
                    drop(queued);
                    tracing::debug!(
                        issue_id = ?issue_id,
                        disposition = ?outcome.disposition,
                        component = "streaming_issue_ledger",
                        "replayed reserved submission returned the retained disposition"
                    );
                    continue;
                }
                IssueIdentityResolution::AlreadyPending => {
                    drop(queued);
                    tracing::debug!(
                        issue_id = ?issue_id,
                        component = "streaming_issue_ledger",
                        "replayed reserved submission is already retained"
                    );
                    continue;
                }
                IssueIdentityResolution::Novel => {}
            }
            let QueuedHandleIssue {
                pending,
                requeue_attempts,
            } = queued;
            let Err((error, pending)) = self.submit_reserved_issue(pending) else {
                continue;
            };
            if !is_retryable_submission_error(&error) {
                // The failure is a deterministic function of this issue, the
                // frozen policy, and monotone ledger state, so requeueing it
                // could only reproduce it. Drop the reservation, releasing its
                // exact charge, and surface the error exactly once.
                drop(pending);
                tracing::error!(
                    error = %error,
                    issue_id = ?issue_id,
                    component = "streaming_issue_ledger",
                    "dropped a reserved submission that cannot be retried"
                );
                return Err(error);
            }
            let Some(next_attempts) = requeue_attempts
                .checked_add(1)
                .filter(|attempts| *attempts <= MAX_SUBMISSION_REQUEUE_ATTEMPTS)
            else {
                drop(pending);
                tracing::error!(
                    error = %error,
                    issue_id = ?issue_id,
                    requeue_attempts,
                    component = "streaming_issue_ledger",
                    "dropped a reserved submission after exhausting its retry bound"
                );
                return Err(error);
            };
            // The move-only reservation goes back with its lease intact, so a
            // later drain retries against fresher shared-budget headroom.
            self.submission
                .queue
                .borrow_mut()
                .push_front(QueuedHandleIssue {
                    pending,
                    requeue_attempts: next_attempts,
                });
            return Err(error);
        }
    }

    fn submit_issue(
        &mut self,
        issue: OrdinaryStreamingIssue,
    ) -> Result<Option<StreamingIssueOutcome>, StreamingReliabilityError> {
        let issue_id = issue.issue_id();
        match self.resolve_issue_identity(&issue_id) {
            IssueIdentityResolution::RetainedOutcome(outcome) => return Ok(Some(outcome)),
            IssueIdentityResolution::AlreadyPending => return Ok(None),
            IssueIdentityResolution::Novel => {}
        }
        // Reserving only after the identity is proven novel keeps an exact
        // replay from taking a receipt-sized charge it can never consume.
        let pending = reserve_pending_issue(&self.budget, issue)?;
        self.submit_reserved_issue(pending)
            .map_err(|(error, _pending)| error)
    }

    // Returning the move-only pending reservation preserves retry authority
    // without an unbudgeted recovery allocation. Callers must first prove the
    // identity novel through `resolve_issue_identity`; this primitive assumes
    // novelty and mutates counters, the summary, and retained receipts.
    #[allow(clippy::result_large_err)]
    fn submit_reserved_issue(
        &mut self,
        pending: PendingIssue,
    ) -> Result<Option<StreamingIssueOutcome>, (StreamingReliabilityError, PendingIssue)> {
        if pending.issue.run != self.run {
            return Err((StreamingReliabilityError::ForeignRun, pending));
        }
        if matches!(pending.issue.scope, StreamingIssueScope::Action { .. }) {
            return Err((
                StreamingReliabilityError::InvalidActionTerminalMembership,
                pending,
            ));
        }
        let Some(input_domain) = pending.issue.scope.input_domain().cloned() else {
            return self.classify_pending(pending).map(Some);
        };
        // Input-scoped constructors set a source position, but the reserved
        // path accepts facts an adapter minted, so unwind with a typed error
        // and the intact lease rather than aborting the worker.
        let Some(position) = pending.issue.order.source_position else {
            return Err((
                StreamingReliabilityError::MissingInputSourcePosition,
                pending,
            ));
        };
        if self
            .input_frontiers
            .get(&input_domain)
            .is_some_and(|frontier| position <= frontier.through)
        {
            return Err((
                StreamingReliabilityError::NonContiguousIssueFrontier,
                pending,
            ));
        }
        let key = PendingInputKey {
            position,
            scope: pending.issue.scope.kind(),
            tiebreaker: pending.issue.order.scope_tiebreaker,
            retry_ordinal: pending.issue.order.retry_ordinal,
        };
        if let Some(domain) = self.pending_inputs.get_mut(&input_domain) {
            if let Some(existing) = domain.pending.get(&key) {
                // The caller proved this exact identity novel, so an occupied
                // ordering slot means different content claims one stable slot.
                tracing::error!(
                    existing_issue_id = ?existing.issue.issue_id(),
                    existing_class = ?existing.issue.class,
                    existing_code = ?existing.issue.code,
                    existing_scope = ?existing.issue.scope,
                    new_issue_id = ?pending.issue.issue_id(),
                    new_class = ?pending.issue.class,
                    new_code = ?pending.issue.code,
                    new_scope = ?pending.issue.scope,
                    position = position.get(),
                    component = "streaming_issue_ledger",
                    "ConflictingIssueSubmission: two distinct issues claim the same pending slot"
                );
                return Err((
                    StreamingReliabilityError::ConflictingIssueSubmission,
                    pending,
                ));
            }
            domain.pending.insert(key, pending);
            return Ok(None);
        }
        // The outer bucket is a new allocation; its inner entry is already
        // covered by the pending reservation minted in `reserve_pending_issue`.
        let bytes = match super::budget::ordered_map_entry_bytes::<
            StreamingInputDomainIdentity,
            RetainedDomainPending,
        >() {
            Ok(bytes) => bytes,
            Err(_) => return Err((StreamingReliabilityError::CounterOverflow, pending)),
        };
        let entry_lease = match self.budget.try_acquire(1, bytes) {
            Ok(lease) => lease,
            Err(error) => return Err((state_budget_error(error), pending)),
        };
        let mut domain = RetainedDomainPending {
            pending: BTreeMap::new(),
            entry_lease,
        };
        domain.pending.insert(key, pending);
        self.pending_inputs.insert(input_domain, domain);
        Ok(None)
    }

    fn resolve_issue_identity(&self, issue_id: &ContentDigest) -> IssueIdentityResolution {
        if let Some(retained) = self.receipts.get(issue_id) {
            return IssueIdentityResolution::RetainedOutcome(retained.outcome);
        }
        let is_pending = self.pending_inputs.values().any(|domain| {
            domain
                .pending
                .values()
                .any(|candidate| candidate.issue.issue_id() == *issue_id)
        }) || self
            .pending_actions
            .values()
            .any(|candidate| candidate.issue_id == *issue_id);
        if is_pending {
            return IssueIdentityResolution::AlreadyPending;
        }
        IssueIdentityResolution::Novel
    }

    fn enqueue_action_failure(
        &mut self,
        evidence: &dyn CheckedActionFailureTerminalEvidenceView,
        issue: OrdinaryStreamingIssue,
    ) -> Result<QueuedActionFailure, StreamingReliabilityError> {
        if evidence.run() != &self.run || issue.run != self.run {
            return Err(StreamingReliabilityError::ForeignRun);
        }
        let action_id = issue
            .scope
            .action_id()
            .ok_or(StreamingReliabilityError::InvalidActionTerminalMembership)?;
        let sequence = issue
            .order
            .global_sequence
            .ok_or(StreamingReliabilityError::InvalidActionTerminalMembership)?;
        if evidence.action_id() != action_id || evidence.sequence() != sequence {
            return Err(StreamingReliabilityError::InvalidActionTerminalMembership);
        }
        let issue_id = issue.issue_id();
        if let Some(existing) = self.pending_actions.values().find(|existing| {
            existing.action_id == action_id
                && existing.sequence == sequence
                && existing.terminal_evidence_digest == evidence.terminal_evidence_digest()
                && existing.issue_id == issue_id
        }) {
            return Ok(QueuedActionFailure {
                reporter_token: existing.reporter_token,
            });
        }
        if self
            .action_frontier
            .is_some_and(|frontier| sequence <= frontier)
        {
            return Err(StreamingReliabilityError::CorruptCheckpointState);
        }
        if self.pending_actions.values().any(|existing| {
            existing.terminal_evidence_digest == evidence.terminal_evidence_digest()
                && existing.issue_id != issue_id
        }) {
            return Err(StreamingReliabilityError::CorruptCheckpointState);
        }
        if let Some(current_token) = self
            .current_action_attempts
            .get(&sequence)
            .map(|current| current.reporter_token)
        {
            let current = self
                .pending_actions
                .get(&current_token)
                .ok_or(StreamingReliabilityError::CorruptActionAttemptIndex)?;
            if current.action_id != action_id
                || current
                    .decision
                    .is_none_or(|decision| decision.disposition != StreamingIssueDisposition::Retry)
                || current
                    .retry_ordinal
                    .checked_add(1)
                    .is_none_or(|expected| expected != issue.order.retry_ordinal)
            {
                return Err(StreamingReliabilityError::CorruptCheckpointState);
            }
        } else if self
            .pending_actions
            .values()
            .any(|existing| existing.action_id == action_id)
        {
            return Err(StreamingReliabilityError::CorruptCheckpointState);
        }
        // Charge the current-trial index entry before any state mutation. A
        // retry reuses the existing entry and needs no new charge.
        let attempt_entry_lease = if self.current_action_attempts.contains_key(&sequence) {
            None
        } else {
            let bytes =
                super::budget::ordered_map_entry_bytes::<GlobalSequence, CurrentActionAttempt>()
                    .map_err(|_| StreamingReliabilityError::CounterOverflow)?;
            Some(
                self.budget
                    .try_acquire(1, bytes)
                    .map_err(state_budget_error)?,
            )
        };
        let pending = reserve_pending_issue(&self.budget, issue)?;
        let reporter_token = self.next_reporter_token;
        self.next_reporter_token = self
            .next_reporter_token
            .checked_add(1)
            .ok_or(StreamingReliabilityError::CounterOverflow)?;
        self.pending_actions.insert(
            reporter_token,
            PendingActionFailure {
                reporter_token,
                run: self.run,
                action_id,
                sequence,
                terminal_evidence_digest: evidence.terminal_evidence_digest(),
                retry_ordinal: pending.issue.order.retry_ordinal,
                issue_id,
                pending: Some(pending),
                decision: None,
            },
        );
        match self.current_action_attempts.get_mut(&sequence) {
            Some(current) => current.reporter_token = reporter_token,
            None => {
                let Some(entry_lease) = attempt_entry_lease else {
                    return Err(StreamingReliabilityError::CorruptCheckpointState);
                };
                self.current_action_attempts.insert(
                    sequence,
                    CurrentActionAttempt {
                        reporter_token,
                        entry_lease,
                    },
                );
            }
        }
        Ok(QueuedActionFailure { reporter_token })
    }

    fn poll_action_failure(
        &mut self,
        queued: QueuedActionFailure,
    ) -> Result<ActionFailureDisposition, StreamingReliabilityError> {
        let mut entry = self
            .pending_actions
            .remove(&queued.reporter_token)
            .ok_or(StreamingReliabilityError::InvalidActionTerminalMembership)?;
        let sequence = entry.sequence;
        if let Some(decision) = entry.decision {
            // The entry is reinserted before returning either way: a refused
            // disposition must not strand its token in the current-trial
            // index or silently release the charge the entry still owns.
            let disposition = action_disposition(&entry, decision);
            self.pending_actions.insert(queued.reporter_token, entry);
            return disposition;
        }
        let is_ready = sequence.get() == 0
            || self
                .action_frontier
                .is_some_and(|frontier| frontier.get() >= sequence.get() - 1);
        if !is_ready {
            self.pending_actions.insert(queued.reporter_token, entry);
            return Ok(ActionFailureDisposition::Pending(queued));
        }
        let Some(pending) = entry.pending.take() else {
            self.pending_actions.insert(queued.reporter_token, entry);
            return Err(StreamingReliabilityError::MissingPendingActionIssue);
        };
        let outcome = match self.classify_pending(pending) {
            Ok(outcome) => outcome,
            Err((error, pending)) => {
                entry.pending = Some(pending);
                self.pending_actions.insert(queued.reporter_token, entry);
                return Err(error);
            }
        };
        let decision = ActionDecisionSnapshot {
            disposition: outcome.disposition,
            retry_ordinal: entry.retry_ordinal,
            needs_admission_fence: outcome.needs_admission_fence,
            issue_id: outcome.issue_id,
        };
        entry.decision = Some(decision);
        let disposition = action_disposition(&entry, decision);
        self.pending_actions.insert(queued.reporter_token, entry);
        disposition
    }

    fn prepare_checked_action_terminal(
        &mut self,
        membership: &dyn CheckedActionTerminalMembershipView,
    ) -> Result<CheckedActionTerminalFact, StreamingReliabilityError> {
        if membership.run() != &self.run {
            return Err(StreamingReliabilityError::ForeignRun);
        }
        let outcome = match membership.outcome() {
            ActionTerminalMembershipOutcomeView::Succeeded => {
                CheckedActionSequenceOutcome::Succeeded
            }
            ActionTerminalMembershipOutcomeView::Failed { issue_id } => {
                let retained = self
                    .receipts
                    .get(&issue_id)
                    .ok_or(StreamingReliabilityError::InvalidActionTerminalMembership)?;
                if retained.outcome.disposition != StreamingIssueDisposition::TerminalActionReceipt
                    || retained.receipt.action_id() != Some(membership.action_id())
                    || retained.receipt.global_sequence() != Some(membership.sequence())
                {
                    return Err(StreamingReliabilityError::InvalidActionTerminalMembership);
                }
                CheckedActionSequenceOutcome::Failed { issue_id }
            }
        };
        let lease = self
            .budget
            .try_acquire(1, size_of::<CheckedActionTerminalFact>())
            .map_err(state_budget_error)?;
        Ok(CheckedActionTerminalFact {
            run: self.run,
            action_id: membership.action_id(),
            sequence: membership.sequence(),
            outcome,
            membership_digest: membership.membership_digest(),
            lease,
        })
    }

    fn retain_action_terminal(
        &mut self,
        fact: CheckedActionTerminalFact,
    ) -> Result<(), StreamingReliabilityError> {
        if fact.run != self.run {
            return Err(StreamingReliabilityError::ForeignRun);
        }
        if let Some(existing) = self.action_terminals.get(&fact.sequence) {
            if existing.fact.action_id != fact.action_id
                || existing.fact.outcome != fact.outcome
                || existing.fact.membership_digest != fact.membership_digest
            {
                return Err(StreamingReliabilityError::InvalidActionTerminalMembership);
            }
            return Ok(());
        }
        if self
            .action_frontier
            .is_some_and(|frontier| fact.sequence <= frontier)
        {
            return Err(StreamingReliabilityError::InvalidActionTerminalMembership);
        }
        if let CheckedActionSequenceOutcome::Failed { issue_id } = fact.outcome {
            let retained = self
                .receipts
                .get(&issue_id)
                .ok_or(StreamingReliabilityError::InvalidActionTerminalMembership)?;
            if retained.outcome.disposition != StreamingIssueDisposition::TerminalActionReceipt {
                return Err(StreamingReliabilityError::InvalidActionTerminalMembership);
            }
        }
        let sequence = fact.sequence;
        let entry_bytes =
            super::budget::ordered_map_entry_bytes::<GlobalSequence, RetainedActionTerminal>()
                .map_err(|_| StreamingReliabilityError::CounterOverflow)?;
        let entry_lease = self
            .budget
            .try_acquire(1, entry_bytes)
            .map_err(state_budget_error)?;
        self.action_terminals
            .insert(sequence, RetainedActionTerminal { fact, entry_lease });
        let Some(mut next) = self
            .action_frontier
            .map_or(Some(0), |frontier| frontier.get().checked_add(1))
        else {
            return Ok(());
        };
        while self
            .action_terminals
            .contains_key(&GlobalSequence::new(next))
        {
            self.action_frontier = Some(GlobalSequence::new(next));
            let Some(incremented) = next.checked_add(1) else {
                break;
            };
            next = incremented;
        }
        Ok(())
    }

    fn prepare_action_gap_closure(
        &self,
        inventory: &dyn FrozenActionInventoryView,
        through: GlobalSequence,
    ) -> Result<CheckedNoMoreActionsBefore, StreamingReliabilityError> {
        if inventory.run() != &self.run {
            return Err(StreamingReliabilityError::ForeignRun);
        }
        if through > inventory.through() {
            return Err(StreamingReliabilityError::InvalidActionTerminalMembership);
        }
        for retained in self
            .action_terminals
            .values()
            .filter(|retained| retained.fact.sequence <= through)
        {
            if !inventory.contains_terminal(retained.fact.sequence, retained.fact.membership_digest)
            {
                return Err(StreamingReliabilityError::InvalidActionTerminalMembership);
            }
        }
        for (sequence, attempt) in self.current_action_attempts.range(..=through) {
            let current = self
                .pending_actions
                .get(&attempt.reporter_token)
                .ok_or(StreamingReliabilityError::CorruptActionAttemptIndex)?;
            if current.sequence != *sequence || !self.action_terminals.contains_key(sequence) {
                return Err(StreamingReliabilityError::InvalidActionTerminalMembership);
            }
        }
        let membership_root = inventory.membership_root();
        let coverage_digest =
            action_gap_coverage_digest(&self.run, &self.action_terminals, through, membership_root);
        let lease = self
            .budget
            .try_acquire(1, ACTION_GAP_CLOSURE_CHARGE_BYTES)
            .map_err(state_budget_error)?;
        Ok(CheckedNoMoreActionsBefore {
            through,
            proof: SealedActionGapClosureProof {
                membership_root,
                coverage_digest,
                lease,
            },
        })
    }

    fn retain_action_gap_closure(
        &mut self,
        closure: CheckedNoMoreActionsBefore,
    ) -> Result<(), StreamingReliabilityError> {
        // Refuse before destructuring so a rejected closure returns its capacity
        // with the dropped token instead of charging the ledger.
        if self
            .action_frontier
            .is_some_and(|frontier| closure.through < frontier)
        {
            return Err(StreamingReliabilityError::InvalidActionTerminalMembership);
        }
        let CheckedNoMoreActionsBefore { through, proof } = closure;
        let SealedActionGapClosureProof {
            membership_root,
            coverage_digest,
            lease,
        } = proof;
        if self.action_gap_closure.as_ref().is_some_and(|existing| {
            existing.through == through
                && (existing.membership_root != membership_root
                    || existing.coverage_digest != coverage_digest)
        }) {
            return Err(StreamingReliabilityError::ForgedActionGapClosure);
        }
        // Assigning replaces any superseded closure, whose drop returns its
        // exact charge, so the ledger retains one closure lease at a time.
        self.action_gap_closure = Some(RetainedActionGapClosure {
            through,
            membership_root,
            coverage_digest,
            lease,
        });
        self.action_frontier = Some(through);
        Ok(())
    }

    fn advance_input_frontier(
        &mut self,
        input_domain: StreamingInputDomainIdentity,
        through: SourcePosition,
    ) -> Result<(), StreamingReliabilityError> {
        if self
            .input_frontiers
            .get(&input_domain)
            .is_some_and(|current| through < current.through)
        {
            return Err(StreamingReliabilityError::NonContiguousIssueFrontier);
        }

        // Acquire the frontier entry before any state mutation, so a refusal
        // leaves both maps and every pending lease untouched. An existing
        // frontier already owns its entry lease and needs no new charge.
        let new_entry_lease = if self.input_frontiers.contains_key(&input_domain) {
            None
        } else {
            let bytes = input_frontier_entry_bytes()
                .map_err(|_| StreamingReliabilityError::CounterOverflow)?;
            Some(
                self.budget
                    .try_acquire(1, bytes)
                    .map_err(state_budget_error)?,
            )
        };

        // Selection and removal share one borrow, so no second lookup can
        // observe a different map and no absent-key branch exists.
        while let Some(domain) = self.pending_inputs.get_mut(&input_domain) {
            let Some(first) = domain.pending.first_entry() else {
                break;
            };
            if first.key().position > through {
                break;
            }
            let (next_key, pending) = first.remove_entry();
            if let Err((error, pending)) = self.classify_pending(pending) {
                // Reinsertion cannot allocate a new outer entry: the bucket was
                // present when the key was drawn and is only removed below.
                let Some(domain) = self.pending_inputs.get_mut(&input_domain) else {
                    return Err(StreamingReliabilityError::CorruptCheckpointState);
                };
                domain.pending.insert(next_key, pending);
                return Err(error);
            }
        }

        match self.input_frontiers.get_mut(&input_domain) {
            Some(current) => current.through = through,
            None => {
                let Some(entry_lease) = new_entry_lease else {
                    return Err(StreamingReliabilityError::CorruptCheckpointState);
                };
                self.input_frontiers.insert(
                    input_domain.clone(),
                    RetainedInputFrontier {
                        through,
                        entry_lease,
                    },
                );
            }
        }
        if self
            .pending_inputs
            .get(&input_domain)
            .is_some_and(|domain| domain.pending.is_empty())
        {
            // Removing the bucket drops its entry lease, releasing the charge.
            self.pending_inputs.remove(&input_domain);
        }
        Ok(())
    }

    // Returning the move-only pending reservation preserves retry authority
    // without an unbudgeted recovery allocation.
    #[allow(clippy::result_large_err)]
    fn classify_pending(
        &mut self,
        pending: PendingIssue,
    ) -> Result<StreamingIssueOutcome, (StreamingReliabilityError, PendingIssue)> {
        let rule = match self.policy.rule_for(&pending.issue) {
            Ok(rule) => rule,
            Err(error) => return Err((error, pending)),
        };
        // Checked before the reservation is consumed: after
        // `budget_owned_receipt_from_reservation` the pending issue can no
        // longer be reconstructed, so a late failure would have no move-only
        // retry value to return.
        let Some(next_ordinal) = self.next_receipt_ordinal.checked_add(1) else {
            return Err((StreamingReliabilityError::CounterOverflow, pending));
        };
        let key = counter_key_for_issue(&pending.issue, rule.rule_id.clone());
        let prior_matching_count = self.counters.get(&key).map_or(0, |counter| counter.count);
        // Acquire the counter entry before minting the receipt, so a refusal
        // here cannot leave a receipt retained against an uncharged counter.
        let counter_lease = if self.counters.contains_key(&key) {
            None
        } else {
            let bytes = match counter_entry_bytes(&key) {
                Ok(bytes) => bytes,
                Err(_) => return Err((StreamingReliabilityError::CounterOverflow, pending)),
            };
            match self.budget.try_acquire(1, bytes) {
                Ok(lease) => Some(lease),
                Err(error) => return Err((state_budget_error(error), pending)),
            }
        };
        let resulting_matching_count = match prior_matching_count.checked_add(1) {
            Some(count) => count,
            None => return Err((StreamingReliabilityError::CounterOverflow, pending)),
        };
        let is_exhausted = prior_matching_count >= u64::from(rule.retry_limit);
        let disposition = if is_exhausted {
            rule.exhausted_disposition
        } else {
            StreamingIssueDisposition::Retry
        };
        let needs_admission_fence = rule
            .admission_fence_count
            .is_some_and(|count| resulting_matching_count >= count.get());
        let threshold = StreamingIssueThresholdReceipt {
            policy_digest: self.policy.digest,
            rule_id: rule.rule_id.clone(),
            prior_matching_count,
            resulting_matching_count,
            retry_ordinal: pending.issue.order.retry_ordinal,
            is_exhausted,
        };
        let issue_id = pending.issue.issue_id();
        let receipt = persisted_receipt_from_issue(&pending.issue, disposition, threshold);
        let mut next_summary = self.summary.clone();
        if let Err(error) = update_summary(&mut next_summary, &receipt, needs_admission_fence) {
            return Err((error, pending));
        }
        let (owned, receipt_entry_lease, pending_lease) =
            match budget_owned_receipt_from_reservation(
                receipt,
                pending.reservation,
                pending.retained_issue_bytes,
            ) {
                Ok(value) => value,
                Err((error, reservation)) => {
                    return Err((
                        error,
                        PendingIssue {
                            issue: pending.issue,
                            reservation,
                            retained_issue_bytes: pending.retained_issue_bytes,
                        },
                    ));
                }
            };
        let outcome = StreamingIssueOutcome {
            issue_id,
            disposition,
            needs_admission_fence,
        };
        match self.counters.get_mut(&key) {
            Some(counter) => counter.count = resulting_matching_count,
            None => {
                let Some(entry_lease) = counter_lease else {
                    return Err((
                        StreamingReliabilityError::CorruptCheckpointState,
                        PendingIssue {
                            issue: pending.issue,
                            reservation: pending_lease,
                            retained_issue_bytes: pending.retained_issue_bytes,
                        },
                    ));
                };
                self.counters.insert(
                    key,
                    RetainedCounter {
                        count: resulting_matching_count,
                        entry_lease,
                    },
                );
            }
        }
        drop(pending_lease);
        self.summary = next_summary;
        self.receipts.insert(
            issue_id,
            RetainedReceipt {
                receipt: owned,
                outcome,
                entry_lease: receipt_entry_lease,
            },
        );
        self.next_receipt_ordinal = next_ordinal;
        Ok(outcome)
    }
}

impl Drop for BudgetOwnedStreamingIssueReporter {
    fn drop(&mut self) {
        // Handle clones outlive the owner through the shared `Rc` endpoint, so
        // the endpoint's terminal state is published here. Unlike
        // `blocking.rs`'s `ExecutorInner`, which constructs and exclusively owns
        // its budgets, this reporter's `StreamingResourceBudget` is
        // caller-supplied and shared with other participants; closing it would
        // starve them. Only reporter-owned charges are released: the queued
        // reservations and the ring-buffer lease by `close`, and every retained
        // pending issue, action reservation, and receipt by the ordinary field
        // drop that follows.
        let _ = self.submission.close();
    }
}

/// Outcome of resolving one deterministic issue identity against the ledger.
///
/// Both the direct and the reserved submission paths resolve through this so an
/// exact replay observes the prior state and never re-enters classification.
enum IssueIdentityResolution {
    /// The identity is already classified; this is its retained prior outcome.
    RetainedOutcome(StreamingIssueOutcome),
    /// The identity is retained for ordered classification but not decided.
    AlreadyPending,
    /// The identity is unknown to the ledger.
    Novel,
}

/// Return whether one ordered-submission failure can succeed on a later drain.
///
/// Only the shared-budget capacity families are transient: their headroom is
/// released by other participants over time. Every other variant is a
/// deterministic function of the issue, the frozen policy, and monotone ledger
/// state, so requeueing it would reproduce it forever. The match is exhaustive
/// with no wildcard so a future variant must be classified deliberately.
fn is_retryable_submission_error(error: &StreamingReliabilityError) -> bool {
    match error {
        // A permanent budget failure reproduces exactly on replay, so it is not
        // retryable even though it arrives through a budget-shaped variant.
        StreamingReliabilityError::StateBudget(StateBudgetFailureCode::PermanentError)
        | StreamingReliabilityError::QuarantineInstallBudget(
            StateBudgetFailureCode::PermanentError,
        )
        | StreamingReliabilityError::ExportReceiptBudget(StateBudgetFailureCode::PermanentError) => {
            false
        }
        StreamingReliabilityError::StateBudget(_)
        | StreamingReliabilityError::QuarantineInstallBudget(_)
        | StreamingReliabilityError::ExportReceiptBudget(_) => true,
        StreamingReliabilityError::InvalidComponentId
        | StreamingReliabilityError::InvalidScopeOrder
        | StreamingReliabilityError::PolicyDigestMismatch
        | StreamingReliabilityError::CounterOverflow
        | StreamingReliabilityError::IllegalDisposition
        | StreamingReliabilityError::IllegalFailRun
        | StreamingReliabilityError::IllegalTerminalInvariant
        | StreamingReliabilityError::ForeignRun
        | StreamingReliabilityError::CorruptCheckpointState
        | StreamingReliabilityError::AmbiguousPolicyRule
        | StreamingReliabilityError::MissingPolicyRule
        | StreamingReliabilityError::NonContiguousIssueFrontier
        | StreamingReliabilityError::InvalidActionTerminalMembership
        | StreamingReliabilityError::IncompleteActionInventory
        | StreamingReliabilityError::ReliabilityStateUnavailable
        | StreamingReliabilityError::QuarantineReceiptUnavailable
        | StreamingReliabilityError::StaleQuarantineTombstoneView
        | StreamingReliabilityError::ExportReceiptRunMismatch
        | StreamingReliabilityError::ExportReceiptGenerationMismatch
        | StreamingReliabilityError::ExportReceiptSinkMismatch
        | StreamingReliabilityError::ExportReceiptAttemptMismatch
        | StreamingReliabilityError::ExportReceiptPolicyMismatch
        | StreamingReliabilityError::ExportReceiptDigestLengthMismatch
        | StreamingReliabilityError::NonContiguousExportCounter
        | StreamingReliabilityError::DerivedExportReceiptUnreachable
        | StreamingReliabilityError::NonFinalGenerationAuthority
        | StreamingReliabilityError::ExportReceiptFailureUnrepresentable
        | StreamingReliabilityError::ExportReceiptClassCodeMismatch
        | StreamingReliabilityError::ExportReceiptRuleMismatch
        | StreamingReliabilityError::ExportReceiptExhaustionMismatch
        | StreamingReliabilityError::ExportReceiptDispositionMismatch
        | StreamingReliabilityError::CorruptActionAttemptIndex
        | StreamingReliabilityError::MissingPendingActionIssue
        | StreamingReliabilityError::ConflictingIssueSubmission
        | StreamingReliabilityError::MissingInputSourcePosition
        | StreamingReliabilityError::ReporterClosed
        | StreamingReliabilityError::UnprovenActionGapClosure
        | StreamingReliabilityError::ForgedActionGapClosure => false,
    }
}

/// Return a proven upper bound on the strict-v2 encoding of the receipt one
/// issue produces.
///
/// The bound is the fixed structural maximum plus the three checked component
/// identifiers at their validated maximum length. Both contributors are proven,
/// so acquiring this bound before serialization and shrinking to the exact
/// encoded length afterwards keeps the transient encoding inside the budget.
fn receipt_encoding_bound_bytes() -> Result<usize, BudgetError> {
    super::budget::checked_sum([
        RECEIPT_ENCODING_FIXED_BOUND_BYTES,
        MAX_COMPONENT_ID_BYTES,
        MAX_COMPONENT_ID_BYTES,
        MAX_COMPONENT_ID_BYTES,
    ])
}

/// Return a proven upper bound on the parsed receipt allocation.
fn parsed_receipt_bound_bytes() -> Result<usize, BudgetError> {
    super::budget::checked_sum([
        size_of::<PersistedStreamingIssueReceipt>(),
        MAX_COMPONENT_ID_BYTES,
        MAX_COMPONENT_ID_BYTES,
        MAX_COMPONENT_ID_BYTES,
    ])
}

/// Return the upper-bound structural charge of one pending-input ordered-map
/// entry.
fn pending_input_entry_bytes() -> Result<usize, BudgetError> {
    super::budget::ordered_map_entry_bytes::<PendingInputKey, PendingIssue>()
}

/// Return the upper-bound structural charge of one retained-receipt ordered-map
/// entry.
fn receipt_entry_bytes() -> Result<usize, BudgetError> {
    super::budget::ordered_map_entry_bytes::<ContentDigest, RetainedReceipt>()
}

/// Return the upper-bound structural charge of one input-frontier ordered-map
/// entry.
fn input_frontier_entry_bytes() -> Result<usize, BudgetError> {
    super::budget::ordered_map_entry_bytes::<StreamingInputDomainIdentity, RetainedInputFrontier>()
}

/// Return the upper-bound structural charge of one counter ordered-map entry,
/// including the checked identifiers owned by its key.
fn counter_entry_bytes(key: &StreamingIssueCounterKey) -> Result<usize, BudgetError> {
    super::budget::checked_sum([
        super::budget::ordered_map_entry_bytes::<StreamingIssueCounterKey, RetainedCounter>()?,
        key.rule_id.retained_bytes(),
        match &key.domain {
            StreamingIssueCounterDomain::Export { exporter_id, .. } => exporter_id.retained_bytes(),
            StreamingIssueCounterDomain::Run
            | StreamingIssueCounterDomain::Input(_)
            | StreamingIssueCounterDomain::Action => 0,
        },
    ])
}

fn reserve_pending_issue(
    budget: &StreamingResourceBudget,
    issue: OrdinaryStreamingIssue,
) -> Result<PendingIssue, StreamingReliabilityError> {
    let retained_issue_bytes =
        retained_issue_bytes(&issue).map_err(|_| StreamingReliabilityError::CounterOverflow)?;
    // Three charged items: the pending issue itself, its ordered-map entry
    // while it waits behind an input frontier, and the encoded receipt that
    // classification will retain. Every byte contributor is derived, and
    // `budget_owned_receipt_from_reservation` shrinks the reservation to its
    // exact retained size on success.
    let total_bytes = super::budget::checked_sum([
        retained_issue_bytes,
        pending_input_entry_bytes().map_err(|_| StreamingReliabilityError::CounterOverflow)?,
        receipt_encoding_bound_bytes().map_err(|_| StreamingReliabilityError::CounterOverflow)?,
        parsed_receipt_bound_bytes().map_err(|_| StreamingReliabilityError::CounterOverflow)?,
        receipt_entry_bytes().map_err(|_| StreamingReliabilityError::CounterOverflow)?,
    ])
    .map_err(|_| StreamingReliabilityError::CounterOverflow)?;
    let reservation = budget
        .try_acquire(3, total_bytes)
        .map_err(state_budget_error)?;
    Ok(PendingIssue {
        issue,
        reservation,
        retained_issue_bytes,
    })
}

fn action_disposition(
    entry: &PendingActionFailure,
    decision: ActionDecisionSnapshot,
) -> Result<ActionFailureDisposition, StreamingReliabilityError> {
    match decision.disposition {
        StreamingIssueDisposition::Retry => {
            Ok(ActionFailureDisposition::Retry(PreparedActionRetry {
                retry_ordinal: decision.retry_ordinal,
            }))
        }
        StreamingIssueDisposition::Backpressure => Ok(ActionFailureDisposition::Backpressure(
            PreparedActionBackpressure {
                needs_admission_fence: decision.needs_admission_fence,
            },
        )),
        StreamingIssueDisposition::TerminalActionReceipt => Ok(
            ActionFailureDisposition::TerminalActionReceipt(PreparedActionFailureIdentity {
                run: entry.run,
                action_id: entry.action_id,
                sequence: entry.sequence,
                issue_id: decision.issue_id,
                terminal_evidence_digest: entry.terminal_evidence_digest,
            }),
        ),
        StreamingIssueDisposition::Quarantine
        | StreamingIssueDisposition::Hole
        | StreamingIssueDisposition::Continue
        | StreamingIssueDisposition::ExportIncomplete
        | StreamingIssueDisposition::FailRun => Err(StreamingReliabilityError::IllegalDisposition),
    }
}

/// Return the exact retained bytes of one ordinary issue.
///
/// Component identifiers charge their retained capacity, not their length, so a
/// short identifier held in an oversized allocation cannot bypass the
/// fixed-memory invariant.
fn retained_issue_bytes(issue: &OrdinaryStreamingIssue) -> Result<usize, BudgetError> {
    super::budget::checked_sum([
        size_of::<OrdinaryStreamingIssue>(),
        issue.code.retained_bytes(),
        issue
            .scope
            .exporter_id()
            .map_or(0, StreamingIssueComponentId::retained_bytes),
    ])
}

/// Return the exact retained bytes of one parsed persisted receipt.
fn parsed_receipt_bytes(receipt: &PersistedStreamingIssueReceipt) -> Result<usize, BudgetError> {
    super::budget::checked_sum([
        size_of::<PersistedStreamingIssueReceipt>(),
        receipt.code.retained_bytes(),
        receipt.threshold.rule_id.retained_bytes(),
        receipt
            .scope
            .exporter_id()
            .map_or(0, StreamingIssueComponentId::retained_bytes),
    ])
}

fn budget_owned_receipt_from_reservation(
    receipt: PersistedStreamingIssueReceipt,
    mut reservation: BudgetLease,
    retained_issue_bytes: usize,
) -> Result<
    (BudgetOwnedStreamingIssueReceipt, BudgetLease, BudgetLease),
    (StreamingReliabilityError, BudgetLease),
> {
    // The reservation already covers the proven encoding bound, so this
    // allocation is inside the budget before it exists.
    let encoded = match serde_json::to_vec(&receipt) {
        Ok(encoded) => encoded,
        Err(_) => {
            return Err((
                StreamingReliabilityError::CorruptCheckpointState,
                reservation,
            ));
        }
    };
    let entry_bytes = match receipt_entry_bytes() {
        Ok(bytes) => bytes,
        Err(_) => return Err((StreamingReliabilityError::CounterOverflow, reservation)),
    };
    let exact_bytes =
        match super::budget::checked_sum([retained_issue_bytes, encoded.len(), entry_bytes]) {
            Ok(bytes) => bytes,
            Err(_) => return Err((StreamingReliabilityError::CounterOverflow, reservation)),
        };
    // Shrinking here is the synchronous settlement of the proven bound to the
    // exact retained charge; it can only ever release capacity.
    if reservation.shrink_to(3, exact_bytes).is_err() {
        return Err((
            StreamingReliabilityError::StateBudget(StateBudgetFailureCode::ByteCapacity),
            reservation,
        ));
    }
    let encoded_lease = match reservation.split_off(1, encoded.len()) {
        Ok(lease) => lease,
        Err(_) => {
            return Err((
                StreamingReliabilityError::CorruptCheckpointState,
                reservation,
            ));
        }
    };
    let entry_lease = match reservation.split_off(1, entry_bytes) {
        Ok(lease) => lease,
        Err(_) => {
            return Err((
                StreamingReliabilityError::CorruptCheckpointState,
                reservation,
            ));
        }
    };
    let facts = CompactIssueReceiptFacts::from_receipt(&receipt);
    let encoded = match BudgetedBytes::new(Bytes::from(encoded), encoded_lease) {
        Ok(encoded) => encoded,
        Err(_) => {
            return Err((
                StreamingReliabilityError::CorruptCheckpointState,
                reservation,
            ));
        }
    };
    // `receipt` is dropped here: only the compact facts and canonical bytes are
    // retained. The returned leases are, in order, the retained receipt, its
    // ordered-map entry authority, and the pending-issue remainder the caller
    // releases after classification.
    Ok((
        BudgetOwnedStreamingIssueReceipt { facts, encoded },
        entry_lease,
        reservation,
    ))
}

fn persisted_receipt_from_issue(
    issue: &OrdinaryStreamingIssue,
    disposition: StreamingIssueDisposition,
    threshold: StreamingIssueThresholdReceipt,
) -> PersistedStreamingIssueReceipt {
    let issue_id = issue.issue_id();
    PersistedStreamingIssueReceipt {
        wire_version: ISSUE_RECEIPT_WIRE_VERSION,
        issue_id,
        run: issue.run,
        scope: issue.scope.clone(),
        class: issue.class,
        stage: issue.stage,
        code: issue.code.clone(),
        semantic_context_digest: issue.semantic_context_digest,
        order: issue.order.clone(),
        terminal_invariant: None,
        disposition,
        threshold,
    }
}

// Canonical, restart-stable digest over the terminal membership one gap closure
// crossed. The reporter can recompute this without the frozen inventory, which
// no longer exists after a restart.
fn action_gap_coverage_digest(
    run: &StreamRunIdentity,
    action_terminals: &BTreeMap<GlobalSequence, RetainedActionTerminal>,
    through: GlobalSequence,
    membership_root: ContentDigest,
) -> ContentDigest {
    let mut hasher = blake3::Hasher::new();
    update_hash_field(
        &mut hasher,
        b"aiperf.streaming.action-gap-closure-coverage.v1",
    );
    update_hash_field(&mut hasher, run.logical_replay_run().as_bytes());
    update_hash_field(&mut hasher, &through.get().to_le_bytes());
    update_hash_field(&mut hasher, membership_root.as_bytes());
    let mut covered: u64 = 0;
    for (sequence, retained) in action_terminals.range(..=through) {
        update_hash_field(&mut hasher, &sequence.get().to_le_bytes());
        update_hash_field(&mut hasher, retained.fact.membership_digest.as_bytes());
        covered = covered.saturating_add(1);
    }
    update_hash_field(&mut hasher, &covered.to_le_bytes());
    ContentDigest::from_bytes(*hasher.finalize().as_bytes())
}

fn counter_key_for_issue(
    issue: &OrdinaryStreamingIssue,
    rule_id: StreamingIssueComponentId,
) -> StreamingIssueCounterKey {
    let domain = match &issue.scope {
        StreamingIssueScope::Run => StreamingIssueCounterDomain::Run,
        StreamingIssueScope::Partition { input_domain, .. }
        | StreamingIssueScope::Record { input_domain, .. }
        | StreamingIssueScope::Session { input_domain, .. } => {
            StreamingIssueCounterDomain::Input(input_domain.clone())
        }
        StreamingIssueScope::Action { .. } => StreamingIssueCounterDomain::Action,
        StreamingIssueScope::Export { exporter_id } => StreamingIssueCounterDomain::Export {
            exporter_id: exporter_id.clone(),
        },
    };
    StreamingIssueCounterKey { domain, rule_id }
}

fn update_summary(
    summary: &mut StreamingIssueSummary,
    receipt: &PersistedStreamingIssueReceipt,
    needs_admission_fence: bool,
) -> Result<(), StreamingReliabilityError> {
    summary.total = summary
        .total
        .checked_add(1)
        .ok_or(StreamingReliabilityError::CounterOverflow)?;
    increment_summary_counter(&mut summary.by_scope, receipt.scope.kind())?;
    increment_summary_counter(&mut summary.by_class, receipt.class)?;
    increment_summary_counter(&mut summary.by_disposition, receipt.disposition)?;
    summary.is_admission_fenced |= needs_admission_fence;
    Ok(())
}

fn increment_summary_counter<K: Ord + Copy>(
    counters: &mut BTreeMap<K, u64>,
    key: K,
) -> Result<(), StreamingReliabilityError> {
    let next = counters
        .get(&key)
        .copied()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or(StreamingReliabilityError::CounterOverflow)?;
    counters.insert(key, next);
    Ok(())
}

const fn budget_failure_code(error: BudgetError) -> StateBudgetFailureCode {
    match error {
        BudgetError::CapacityUnavailable | BudgetError::RequestExceedsCapacity => {
            StateBudgetFailureCode::ByteCapacity
        }
        BudgetError::ZeroCapacity | BudgetError::PermitCountTooLarge => {
            StateBudgetFailureCode::ItemCapacity
        }
        // A closed budget, a lease that cannot grow, a miscomputed charge, and
        // an overflowed accounting total are all terminal: the same submission
        // replayed against the same budget fails identically, so classifying
        // them as capacity pressure would spin a retry loop forever.
        BudgetError::Closed
        | BudgetError::CannotGrowLease
        | BudgetError::InvalidFragmentItemCharge { .. }
        | BudgetError::ActionPayloadUndercharged { .. }
        | BudgetError::PartialLeasedBuffer { .. }
        | BudgetError::AccountingOverflow => StateBudgetFailureCode::PermanentError,
    }
}

fn state_budget_error(error: BudgetError) -> StreamingReliabilityError {
    StreamingReliabilityError::StateBudget(budget_failure_code(error))
}

/// Sole mutable host reliability owner and checkpoint participant.
///
/// The synchronous action methods establish the required no-borrow-across-await
/// boundary. Their defaults refuse: no precharged detailed-state owner backs
/// them.
#[async_trait(?Send)]
pub trait StreamingIssueReporter {
    /// Return the cloneable adapter injection handle.
    fn handle(&self) -> StreamingIssueReporterHandle;

    /// Drain the handle submission queue at an explicit event boundary.
    ///
    /// Adapters hold a [`StreamingIssueReporterHandle`], which only enqueues
    /// into a bounded ring; this owner is the only thing that classifies and
    /// retains what the ring holds. Every other drain in this trait is
    /// incidental to some other operation, so a run that reports issues but
    /// performs none of those operations would let the ring fill and silently
    /// discard reports at capacity.
    ///
    /// This is the seam the pipeline's periodic tick calls, which makes
    /// draining a scheduled action the loop owns rather than a side effect of
    /// committing a checkpoint generation.
    fn drain_reports(&mut self) -> Result<(), StreamingReliabilityError> {
        Ok(())
    }

    /// Retain checked failed-action evidence without advancing the action frontier.
    fn enqueue_failed_action(
        &mut self,
        _evidence: &dyn CheckedActionFailureTerminalEvidenceView,
        _issue: OrdinaryStreamingIssue,
    ) -> Result<QueuedActionFailure, StreamingReliabilityError> {
        Err(StreamingReliabilityError::ReliabilityStateUnavailable)
    }

    /// Poll one retained failed action at an explicit synchronous event boundary.
    fn poll_failed_action(
        &mut self,
        _queued: QueuedActionFailure,
    ) -> Result<ActionFailureDisposition, StreamingReliabilityError> {
        Err(StreamingReliabilityError::ReliabilityStateUnavailable)
    }

    /// Mint one checked action terminal fact from sealed membership.
    fn prepare_action_terminal(
        &mut self,
        _membership: &dyn CheckedActionTerminalMembershipView,
    ) -> Result<CheckedActionTerminalFact, StreamingReliabilityError> {
        Err(StreamingReliabilityError::ReliabilityStateUnavailable)
    }

    /// Mint one dense action gap proof from the immutable action inventory.
    fn prepare_no_more_actions_before(
        &mut self,
        _inventory: &dyn FrozenActionInventoryView,
        _through: GlobalSequence,
    ) -> Result<CheckedNoMoreActionsBefore, StreamingReliabilityError> {
        Err(StreamingReliabilityError::ReliabilityStateUnavailable)
    }

    /// Submit an ordered update to the budget-owned ledger.
    async fn report(
        &mut self,
        _update: IssueSequenceUpdate,
    ) -> Result<Option<StreamingIssueOutcome>, StreamingReliabilityError> {
        Err(StreamingReliabilityError::ReliabilityStateUnavailable)
    }

    /// Borrow deterministic matching counters.
    fn counters(&self) -> StreamingIssueCounterView<'_> {
        StreamingIssueCounterView { counters: None }
    }

    /// Return the current fixed-size summary.
    fn summary(&self) -> Result<StreamingIssueSummary, StreamingReliabilityError> {
        Ok(StreamingIssueSummary::empty())
    }
}

#[async_trait(?Send)]
impl StreamingIssueReporter for BudgetOwnedStreamingIssueReporter {
    fn drain_reports(&mut self) -> Result<(), StreamingReliabilityError> {
        self.drain_submission_queue()
    }

    fn handle(&self) -> StreamingIssueReporterHandle {
        StreamingIssueReporterHandle {
            inner: self.submission.clone(),
        }
    }

    fn enqueue_failed_action(
        &mut self,
        evidence: &dyn CheckedActionFailureTerminalEvidenceView,
        issue: OrdinaryStreamingIssue,
    ) -> Result<QueuedActionFailure, StreamingReliabilityError> {
        self.drain_submission_queue()?;
        self.enqueue_action_failure(evidence, issue)
    }
    fn poll_failed_action(
        &mut self,
        queued: QueuedActionFailure,
    ) -> Result<ActionFailureDisposition, StreamingReliabilityError> {
        self.drain_submission_queue()?;
        self.poll_action_failure(queued)
    }

    fn prepare_action_terminal(
        &mut self,
        membership: &dyn CheckedActionTerminalMembershipView,
    ) -> Result<CheckedActionTerminalFact, StreamingReliabilityError> {
        self.drain_submission_queue()?;
        self.prepare_checked_action_terminal(membership)
    }

    fn prepare_no_more_actions_before(
        &mut self,
        inventory: &dyn FrozenActionInventoryView,
        through: GlobalSequence,
    ) -> Result<CheckedNoMoreActionsBefore, StreamingReliabilityError> {
        self.drain_submission_queue()?;
        self.prepare_action_gap_closure(inventory, through)
    }

    async fn report(
        &mut self,
        update: IssueSequenceUpdate,
    ) -> Result<Option<StreamingIssueOutcome>, StreamingReliabilityError> {
        self.drain_submission_queue()?;
        match update {
            IssueSequenceUpdate::Issue(issue) => self.submit_issue(issue),
            IssueSequenceUpdate::NoMoreBefore {
                input_domain,
                through,
            } => {
                self.advance_input_frontier(input_domain, through)?;
                Ok(None)
            }
            IssueSequenceUpdate::CheckedActionTerminal(fact) => {
                self.retain_action_terminal(fact)?;
                Ok(None)
            }
            IssueSequenceUpdate::CheckedNoMoreActionsBefore(closure) => {
                self.retain_action_gap_closure(closure)?;
                Ok(None)
            }
        }
    }

    fn counters(&self) -> StreamingIssueCounterView<'_> {
        StreamingIssueCounterView {
            counters: Some(&self.counters),
        }
    }

    fn summary(&self) -> Result<StreamingIssueSummary, StreamingReliabilityError> {
        Ok(self.summary.clone())
    }
}

#[cfg(test)]
enum HostFailure {
    RunAuthorityMismatch,
    SourceIdentityAuthorityMismatch,
    PublicationProofMismatch,
    WriterLeaseMismatch,
    CasExpectationMismatch,
    SecurityAuthorityMismatch,
    ConflictingStableContent,
    ImpossibleTruthfulOrdering,
    ImpossibleTruthfulWatermark,
    ImpossibleTruthfulCut,
    FrozenSemanticDrift,
    AccountingCorruption,
}

#[cfg(test)]
struct VerifiedHostIssue {
    invariant: StreamingTerminalInvariant,
}

#[cfg(test)]
fn classify_host_failure(failure: HostFailure) -> VerifiedHostIssue {
    let invariant = match failure {
        HostFailure::RunAuthorityMismatch => StreamingTerminalInvariant::RunAuthorityMismatch,
        HostFailure::SourceIdentityAuthorityMismatch => {
            StreamingTerminalInvariant::SourceIdentityAuthorityMismatch
        }
        HostFailure::PublicationProofMismatch => {
            StreamingTerminalInvariant::PublicationProofMismatch
        }
        HostFailure::WriterLeaseMismatch => StreamingTerminalInvariant::WriterLeaseMismatch,
        HostFailure::CasExpectationMismatch => StreamingTerminalInvariant::CasExpectationMismatch,
        HostFailure::SecurityAuthorityMismatch => {
            StreamingTerminalInvariant::SecurityAuthorityMismatch
        }
        HostFailure::ConflictingStableContent => {
            StreamingTerminalInvariant::ConflictingStableContent
        }
        HostFailure::ImpossibleTruthfulOrdering => {
            StreamingTerminalInvariant::ImpossibleTruthfulOrdering
        }
        HostFailure::ImpossibleTruthfulWatermark => {
            StreamingTerminalInvariant::ImpossibleTruthfulWatermark
        }
        HostFailure::ImpossibleTruthfulCut => StreamingTerminalInvariant::ImpossibleTruthfulCut,
        HostFailure::FrozenSemanticDrift => StreamingTerminalInvariant::FrozenSemanticDrift,
        HostFailure::AccountingCorruption => StreamingTerminalInvariant::AccountingCorruption,
    };
    VerifiedHostIssue { invariant }
}

#[cfg(test)]
fn fail_run_decision(verified: &VerifiedHostIssue) -> StreamingIssueDecision {
    StreamingIssueDecision {
        disposition: StreamingIssueDisposition::FailRun,
        rule: StreamingIssueThresholdRule {
            rule_id: StreamingIssueComponentId("host_terminal_invariant".to_owned()),
            scope: StreamingIssueScopeKind::Run,
            class: StreamingIssueClass::Invariant,
            code: Some(StreamingIssueComponentId(
                terminal_invariant_code(verified.invariant).to_owned(),
            )),
            retry_limit: 0,
            exhausted_disposition: StreamingIssueDisposition::FailRun,
            admission_fence_count: None,
        },
        needs_admission_fence: true,
    }
}

impl StreamingIssueDecision {
    /// Borrow the host disposition selected for this decision.
    #[must_use]
    pub const fn disposition(&self) -> StreamingIssueDisposition {
        self.disposition
    }
}

fn policy_digest(rules: &[StreamingIssueThresholdRule]) -> ContentDigest {
    let mut hasher = blake3::Hasher::new();
    update_hash_field(&mut hasher, b"aiperf.streaming.issue-policy.v1");
    for rule in rules {
        update_hash_field(&mut hasher, rule.rule_id.as_str().as_bytes());
        update_hash_field(&mut hasher, scope_kind_tag(rule.scope));
        update_hash_field(&mut hasher, issue_class_tag(rule.class));
        update_hash_field(&mut hasher, &[u8::from(rule.code.is_some())]);
        if let Some(code) = &rule.code {
            update_hash_field(&mut hasher, code.as_str().as_bytes());
        }
        update_hash_field(&mut hasher, &rule.retry_limit.to_le_bytes());
        update_hash_field(&mut hasher, disposition_tag(rule.exhausted_disposition));
        update_hash_field(
            &mut hasher,
            &[u8::from(rule.admission_fence_count.is_some())],
        );
        if let Some(count) = rule.admission_fence_count {
            update_hash_field(&mut hasher, &count.get().to_le_bytes());
        }
    }
    ContentDigest::from_bytes(*hasher.finalize().as_bytes())
}

fn issue_id(
    issue: &OrdinaryStreamingIssue,
    terminal_invariant: Option<StreamingTerminalInvariant>,
) -> ContentDigest {
    let mut hasher = blake3::Hasher::new();
    update_hash_field(&mut hasher, b"aiperf.streaming.issue-receipt.v2");
    update_hash_field(&mut hasher, issue.run.logical_replay_run().as_bytes());
    hash_scope(&mut hasher, &issue.scope);
    update_hash_field(&mut hasher, issue_class_tag(issue.class));
    update_hash_field(&mut hasher, failure_stage_tag(issue.stage));
    update_hash_field(&mut hasher, issue.code.as_str().as_bytes());
    update_hash_field(&mut hasher, issue.semantic_context_digest.as_bytes());
    update_hash_field(&mut hasher, &[u8::from(issue.order.input_domain.is_some())]);
    if let Some(input_domain) = &issue.order.input_domain {
        update_hash_field(&mut hasher, input_domain.stream_identity.as_bytes());
        update_hash_field(&mut hasher, input_domain.source_identity.as_bytes());
    }
    update_hash_field(
        &mut hasher,
        &[u8::from(issue.order.source_position.is_some())],
    );
    if let Some(source_position) = issue.order.source_position {
        update_hash_field(&mut hasher, &source_position.get().to_le_bytes());
    }
    update_hash_field(
        &mut hasher,
        &[u8::from(issue.order.global_sequence.is_some())],
    );
    if let Some(global_sequence) = issue.order.global_sequence {
        update_hash_field(&mut hasher, &global_sequence.get().to_le_bytes());
    }
    update_hash_field(&mut hasher, &issue.order.retry_ordinal.to_le_bytes());
    update_hash_field(&mut hasher, issue.order.scope_tiebreaker.as_bytes());
    update_hash_field(&mut hasher, &[u8::from(terminal_invariant.is_some())]);
    if let Some(invariant) = terminal_invariant {
        update_hash_field(&mut hasher, terminal_invariant_tag(invariant));
    }
    ContentDigest::from_bytes(*hasher.finalize().as_bytes())
}

fn hash_scope(hasher: &mut blake3::Hasher, scope: &StreamingIssueScope) {
    update_hash_field(hasher, scope_kind_tag(scope.kind()));
    match scope {
        StreamingIssueScope::Run => {}
        StreamingIssueScope::Partition {
            input_domain,
            object,
        } => {
            update_hash_field(hasher, input_domain.stream_identity.as_bytes());
            update_hash_field(hasher, input_domain.source_identity.as_bytes());
            update_hash_field(hasher, object.as_bytes());
        }
        StreamingIssueScope::Record {
            input_domain,
            record_id,
        } => {
            update_hash_field(hasher, input_domain.stream_identity.as_bytes());
            update_hash_field(hasher, input_domain.source_identity.as_bytes());
            update_hash_field(hasher, record_id.as_bytes());
        }
        StreamingIssueScope::Session {
            input_domain,
            session_key,
        } => {
            update_hash_field(hasher, input_domain.stream_identity.as_bytes());
            update_hash_field(hasher, input_domain.source_identity.as_bytes());
            update_hash_field(hasher, session_key.as_bytes());
        }
        StreamingIssueScope::Action { action_id } => {
            update_hash_field(hasher, action_id.as_bytes());
        }
        StreamingIssueScope::Export { exporter_id } => {
            update_hash_field(hasher, exporter_id.as_str().as_bytes());
        }
    }
}

fn update_hash_field(hasher: &mut blake3::Hasher, field: &[u8]) {
    hasher.update(&(field.len() as u64).to_le_bytes());
    hasher.update(field);
}

const fn scope_kind_tag(scope: StreamingIssueScopeKind) -> &'static [u8] {
    match scope {
        StreamingIssueScopeKind::Run => b"run",
        StreamingIssueScopeKind::Partition => b"partition",
        StreamingIssueScopeKind::Record => b"record",
        StreamingIssueScopeKind::Session => b"session",
        StreamingIssueScopeKind::Action => b"action",
        StreamingIssueScopeKind::Export => b"export",
    }
}

const fn issue_class_tag(class: StreamingIssueClass) -> &'static [u8] {
    match class {
        StreamingIssueClass::Retryable => b"retryable",
        StreamingIssueClass::Permanent => b"permanent",
        StreamingIssueClass::Invariant => b"invariant",
        StreamingIssueClass::Capacity => b"capacity",
    }
}

const fn disposition_tag(disposition: StreamingIssueDisposition) -> &'static [u8] {
    match disposition {
        StreamingIssueDisposition::Retry => b"retry",
        StreamingIssueDisposition::Backpressure => b"backpressure",
        StreamingIssueDisposition::Quarantine => b"quarantine",
        StreamingIssueDisposition::Hole => b"hole",
        StreamingIssueDisposition::Continue => b"continue",
        StreamingIssueDisposition::TerminalActionReceipt => b"terminal_action_receipt",
        StreamingIssueDisposition::ExportIncomplete => b"export_incomplete",
        StreamingIssueDisposition::FailRun => b"fail_run",
    }
}

const fn failure_stage_tag(stage: StreamingFailureStage) -> &'static [u8] {
    match stage {
        StreamingFailureStage::Source => b"source",
        StreamingFailureStage::Acquisition => b"acquisition",
        StreamingFailureStage::Decode => b"decode",
        StreamingFailureStage::Ordering => b"ordering",
        StreamingFailureStage::StateBudget => b"state_budget",
        StreamingFailureStage::Session => b"session",
        StreamingFailureStage::Placement => b"placement",
        StreamingFailureStage::Dispatch => b"dispatch",
        StreamingFailureStage::Checkpoint => b"checkpoint",
        StreamingFailureStage::Result => b"result",
    }
}

const fn terminal_invariant_tag(invariant: StreamingTerminalInvariant) -> &'static [u8] {
    terminal_invariant_code(invariant).as_bytes()
}

const fn terminal_invariant_code(invariant: StreamingTerminalInvariant) -> &'static str {
    match invariant {
        StreamingTerminalInvariant::RunAuthorityMismatch => "run_authority_mismatch",
        StreamingTerminalInvariant::SourceIdentityAuthorityMismatch => {
            "source_identity_authority_mismatch"
        }
        StreamingTerminalInvariant::PublicationProofMismatch => "publication_proof_mismatch",
        StreamingTerminalInvariant::WriterLeaseMismatch => "writer_lease_mismatch",
        StreamingTerminalInvariant::CasExpectationMismatch => "cas_expectation_mismatch",
        StreamingTerminalInvariant::SecurityAuthorityMismatch => "security_authority_mismatch",
        StreamingTerminalInvariant::ConflictingStableContent => "conflicting_stable_content",
        StreamingTerminalInvariant::ImpossibleTruthfulOrdering => "impossible_truthful_ordering",
        StreamingTerminalInvariant::ImpossibleTruthfulWatermark => "impossible_truthful_watermark",
        StreamingTerminalInvariant::ImpossibleTruthfulCut => "impossible_truthful_cut",
        StreamingTerminalInvariant::FrozenSemanticDrift => "frozen_semantic_drift",
        StreamingTerminalInvariant::AccountingCorruption => "accounting_corruption",
    }
}

#[cfg(test)]
#[allow(dead_code)]
mod tests {
    /// Exact bytes every reporter charges for its bounded submission ring
    /// buffer; test budgets are written relative to it so a change in
    /// `QueuedHandleIssue`'s layout cannot silently starve them.
    const QUEUE_CHARGE_BYTES: usize = MAX_QUEUED_SUBMISSIONS * size_of::<QueuedHandleIssue>();

    use super::*;
    use crate::streaming::{
        action::{
            ActionTerminalMembershipOutcomeView, CheckedActionFailureTerminalEvidence,
            CheckedActionTerminalMembership, FrozenActionInventory,
        },
        failure::{
            ActionExecutionError, ActionFailureCode, DecodeFailureCode, SessionCoordinatorError,
            SessionFailureCode, StreamFormatError,
        },
        identity::LogicalReplayRunId,
    };

    fn component(value: &str) -> StreamingIssueComponentId {
        StreamingIssueComponentId::new(value)
            .unwrap_or_else(|error| panic!("valid component ID: {error}"))
    }

    fn record_issue() -> OrdinaryStreamingIssue {
        OrdinaryStreamingIssue::record(
            StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x11; 32])),
            StreamingInputDomainIdentity::new(
                ContentDigest::from_bytes([0x21; 32]),
                ImmutableObjectIdentity::from_bytes([0x20; 32]),
            ),
            StableRecordId::from_bytes([0x22; 32]),
            StreamingIssueClass::Permanent,
            ContentDigest::from_bytes([0x33; 32]),
            SourcePosition::new(7),
            0,
            ContentDigest::from_bytes([0x44; 32]),
            OrdinaryStreamingFailure::Format(StreamFormatError::decode(DecodeFailureCode::Syntax)),
        )
        .unwrap_or_else(|error| panic!("valid record issue: {error}"))
    }

    fn rule(id: &str, code: Option<&str>, retry_limit: u32) -> StreamingIssueThresholdRule {
        StreamingIssueThresholdRule::new(
            component(id),
            StreamingIssueScopeKind::Record,
            StreamingIssueClass::Permanent,
            code.map(component),
            retry_limit,
            StreamingIssueDisposition::Quarantine,
            None,
        )
        .unwrap_or_else(|error| panic!("valid rule: {error}"))
    }

    fn action_rule(
        id: &str,
        retry_limit: u32,
        exhausted: StreamingIssueDisposition,
    ) -> StreamingIssueThresholdRule {
        StreamingIssueThresholdRule::new(
            component(id),
            StreamingIssueScopeKind::Action,
            StreamingIssueClass::Permanent,
            None,
            retry_limit,
            exhausted,
            None,
        )
        .unwrap_or_else(|error| panic!("valid action rule: {error}"))
    }

    fn action_issue(sequence: u64, retry_ordinal: u32) -> OrdinaryStreamingIssue {
        OrdinaryStreamingIssue::action(
            StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x81; 32])),
            StableActionId::from_bytes([sequence as u8 + 1; 32]),
            StreamingIssueClass::Permanent,
            ContentDigest::from_bytes([0x82; 32]),
            GlobalSequence::new(sequence),
            retry_ordinal,
            ContentDigest::from_bytes([sequence as u8 + 3; 32]),
            OrdinaryStreamingFailure::Action(ActionExecutionError::action(
                ActionFailureCode::Endpoint,
            )),
        )
        .unwrap_or_else(|error| panic!("valid action issue: {error}"))
    }

    fn copy_rule(rule: &StreamingIssueThresholdRule) -> StreamingIssueThresholdRule {
        StreamingIssueThresholdRule {
            rule_id: rule.rule_id.clone(),
            scope: rule.scope,
            class: rule.class,
            code: rule.code.clone(),
            retry_limit: rule.retry_limit,
            exhausted_disposition: rule.exhausted_disposition,
            admission_fence_count: rule.admission_fence_count,
        }
    }

    fn ordinary_decision(
        policy: &PreparedStreamingIssuePolicy,
        issue: &OrdinaryStreamingIssue,
        prior_matching_count: u64,
    ) -> Result<(StreamingIssueDecision, StreamingIssueThresholdReceipt), StreamingReliabilityError>
    {
        let rule = policy.rule_for(issue)?;
        let resulting_matching_count = prior_matching_count
            .checked_add(1)
            .ok_or(StreamingReliabilityError::CounterOverflow)?;
        let is_exhausted = prior_matching_count >= u64::from(rule.retry_limit);
        let disposition = if is_exhausted {
            rule.exhausted_disposition
        } else {
            StreamingIssueDisposition::Retry
        };
        let needs_admission_fence = rule
            .admission_fence_count
            .is_some_and(|count| resulting_matching_count >= count.get());
        Ok((
            StreamingIssueDecision {
                disposition,
                rule: copy_rule(rule),
                needs_admission_fence,
            },
            StreamingIssueThresholdReceipt {
                policy_digest: policy.digest,
                rule_id: rule.rule_id.clone(),
                prior_matching_count,
                resulting_matching_count,
                retry_ordinal: issue.order.retry_ordinal,
                is_exhausted,
            },
        ))
    }

    #[test]
    fn exhaustive_classifier_maps_only_the_terminal_boundary() {
        let cases = [
            (
                HostFailure::RunAuthorityMismatch,
                StreamingTerminalInvariant::RunAuthorityMismatch,
            ),
            (
                HostFailure::SourceIdentityAuthorityMismatch,
                StreamingTerminalInvariant::SourceIdentityAuthorityMismatch,
            ),
            (
                HostFailure::PublicationProofMismatch,
                StreamingTerminalInvariant::PublicationProofMismatch,
            ),
            (
                HostFailure::WriterLeaseMismatch,
                StreamingTerminalInvariant::WriterLeaseMismatch,
            ),
            (
                HostFailure::CasExpectationMismatch,
                StreamingTerminalInvariant::CasExpectationMismatch,
            ),
            (
                HostFailure::SecurityAuthorityMismatch,
                StreamingTerminalInvariant::SecurityAuthorityMismatch,
            ),
            (
                HostFailure::ConflictingStableContent,
                StreamingTerminalInvariant::ConflictingStableContent,
            ),
            (
                HostFailure::ImpossibleTruthfulOrdering,
                StreamingTerminalInvariant::ImpossibleTruthfulOrdering,
            ),
            (
                HostFailure::ImpossibleTruthfulWatermark,
                StreamingTerminalInvariant::ImpossibleTruthfulWatermark,
            ),
            (
                HostFailure::ImpossibleTruthfulCut,
                StreamingTerminalInvariant::ImpossibleTruthfulCut,
            ),
            (
                HostFailure::FrozenSemanticDrift,
                StreamingTerminalInvariant::FrozenSemanticDrift,
            ),
            (
                HostFailure::AccountingCorruption,
                StreamingTerminalInvariant::AccountingCorruption,
            ),
        ];
        for (failure, expected) in cases {
            let verified = classify_host_failure(failure);
            assert_eq!(verified.invariant, expected);
            assert_eq!(
                fail_run_decision(&verified).disposition,
                StreamingIssueDisposition::FailRun
            );
        }
    }

    #[test]
    fn complete_scope_class_disposition_product_is_closed() {
        let scopes = [
            StreamingIssueScopeKind::Run,
            StreamingIssueScopeKind::Partition,
            StreamingIssueScopeKind::Record,
            StreamingIssueScopeKind::Session,
            StreamingIssueScopeKind::Action,
            StreamingIssueScopeKind::Export,
        ];
        let classes = [
            StreamingIssueClass::Retryable,
            StreamingIssueClass::Permanent,
            StreamingIssueClass::Invariant,
            StreamingIssueClass::Capacity,
        ];
        let dispositions = [
            StreamingIssueDisposition::Retry,
            StreamingIssueDisposition::Backpressure,
            StreamingIssueDisposition::Quarantine,
            StreamingIssueDisposition::Hole,
            StreamingIssueDisposition::Continue,
            StreamingIssueDisposition::TerminalActionReceipt,
            StreamingIssueDisposition::ExportIncomplete,
            StreamingIssueDisposition::FailRun,
        ];

        for scope in scopes {
            for class in classes {
                for disposition in dispositions {
                    let expected = if class == StreamingIssueClass::Invariant
                        || scope == StreamingIssueScopeKind::Run
                    {
                        false
                    } else {
                        match scope {
                            StreamingIssueScopeKind::Partition => matches!(
                                disposition,
                                StreamingIssueDisposition::Retry
                                    | StreamingIssueDisposition::Backpressure
                                    | StreamingIssueDisposition::Hole
                            ),
                            StreamingIssueScopeKind::Record | StreamingIssueScopeKind::Session => {
                                matches!(
                                    disposition,
                                    StreamingIssueDisposition::Retry
                                        | StreamingIssueDisposition::Backpressure
                                        | StreamingIssueDisposition::Quarantine
                                )
                            }
                            StreamingIssueScopeKind::Action => matches!(
                                disposition,
                                StreamingIssueDisposition::Retry
                                    | StreamingIssueDisposition::Backpressure
                                    | StreamingIssueDisposition::TerminalActionReceipt
                            ),
                            StreamingIssueScopeKind::Export => matches!(
                                disposition,
                                StreamingIssueDisposition::Retry
                                    | StreamingIssueDisposition::Backpressure
                                    | StreamingIssueDisposition::ExportIncomplete
                            ),
                            StreamingIssueScopeKind::Run => false,
                        }
                    };
                    assert_eq!(
                        is_allowed_authored_disposition(scope, class, disposition),
                        expected,
                        "scope={scope:?} class={class:?} disposition={disposition:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn ordinary_policy_never_constructs_fail_run_or_invariant() {
        assert!(
            StreamingIssueThresholdRule::new(
                component("terminal"),
                StreamingIssueScopeKind::Action,
                StreamingIssueClass::Permanent,
                None,
                0,
                StreamingIssueDisposition::FailRun,
                None,
            )
            .is_err()
        );
        let mut issue = record_issue();
        issue.class = StreamingIssueClass::Invariant;
        assert_eq!(
            OrdinaryStreamingIssue::new(
                issue.run,
                issue.scope,
                issue.class,
                issue.semantic_context_digest,
                issue.order,
                issue.failure,
            ),
            Err(StreamingIssueValidationError::InvariantIsHostOwned)
        );
    }

    #[test]
    fn strict_persisted_wire_rejects_unknown_fields() {
        let policy = PreparedStreamingIssuePolicy::new(vec![
            rule("syntax", Some("syntax"), 1),
            rule("record_default", None, 0),
        ])
        .unwrap_or_else(|error| panic!("valid policy: {error}"));
        let issue = record_issue();
        let (decision, threshold) = ordinary_decision(&policy, &issue, 0)
            .unwrap_or_else(|error| panic!("valid decision: {error}"));
        let receipt = PersistedStreamingIssueReceipt {
            wire_version: ISSUE_RECEIPT_WIRE_VERSION,
            issue_id: issue.issue_id(),
            run: *issue.run(),
            scope: issue.scope.clone(),
            class: issue.class,
            stage: issue.stage,
            code: issue.code.clone(),
            semantic_context_digest: issue.semantic_context_digest,
            order: issue.order.clone(),
            terminal_invariant: None,
            disposition: decision.disposition,
            threshold,
        };
        let value = serde_json::to_value(receipt)
            .unwrap_or_else(|error| panic!("serialize receipt: {error}"));

        let mut root_tamper = value.clone();
        root_tamper
            .as_object_mut()
            .unwrap_or_else(|| panic!("receipt object"))
            .insert("unexpected".to_owned(), serde_json::Value::Bool(true));
        assert!(serde_json::from_value::<PersistedStreamingIssueReceiptWire>(root_tamper).is_err());

        let mut threshold_tamper = value;
        threshold_tamper["threshold"]
            .as_object_mut()
            .unwrap_or_else(|| panic!("threshold object"))
            .insert("unexpected".to_owned(), serde_json::Value::Bool(true));
        assert!(
            serde_json::from_value::<PersistedStreamingIssueReceiptWire>(threshold_tamper).is_err()
        );
    }

    #[test]
    fn terminal_action_receipt_is_the_only_branch_with_failure_identity() {
        let retry = ActionFailureDisposition::Retry(PreparedActionRetry { retry_ordinal: 2 });
        let backpressure = ActionFailureDisposition::Backpressure(PreparedActionBackpressure {
            needs_admission_fence: true,
        });
        let terminal =
            ActionFailureDisposition::TerminalActionReceipt(PreparedActionFailureIdentity {
                run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([1; 32])),
                action_id: StableActionId::from_bytes([2; 32]),
                sequence: GlobalSequence::new(3),
                issue_id: ContentDigest::from_bytes([4; 32]),
                terminal_evidence_digest: ContentDigest::from_bytes([5; 32]),
            });

        assert!(matches!(retry, ActionFailureDisposition::Retry(_)));
        assert!(matches!(
            backpressure,
            ActionFailureDisposition::Backpressure(_)
        ));
        assert!(matches!(
            terminal,
            ActionFailureDisposition::TerminalActionReceipt(_)
        ));
    }

    #[test]
    fn checked_action_view_outcome_maps_without_open_terminal_construction() {
        let succeeded = ActionTerminalMembershipOutcomeView::Succeeded;
        let failed = ActionTerminalMembershipOutcomeView::Failed {
            issue_id: ContentDigest::from_bytes([7; 32]),
        };
        assert!(matches!(
            succeeded,
            ActionTerminalMembershipOutcomeView::Succeeded
        ));
        assert!(matches!(
            failed,
            ActionTerminalMembershipOutcomeView::Failed { .. }
        ));
    }

    #[test]
    fn failed_action_poll_is_ordered_idempotent_and_type_state_exact() {
        let action_budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 65,
            max_bytes: QUEUE_CHARGE_BYTES + 64 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid action budget: {error}"));
        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x81; 32]));
        let policy = PreparedStreamingIssuePolicy::new([action_rule(
            "action_default",
            0,
            StreamingIssueDisposition::TerminalActionReceipt,
        )])
        .unwrap_or_else(|error| panic!("valid action policy: {error}"));
        let mut reporter = BudgetOwnedStreamingIssueReporter::new(run, policy, action_budget)
            .unwrap_or_else(|error| panic!("budget-owned reporter: {error}"));

        let issue = action_issue(1, 0);
        let evidence = CheckedActionFailureTerminalEvidence::for_test(
            run,
            issue
                .scope()
                .action_id()
                .unwrap_or_else(|| panic!("action ID")),
            GlobalSequence::new(1),
            ContentDigest::from_bytes([0x91; 32]),
        );
        let queued = reporter
            .enqueue_failed_action(&evidence, issue)
            .unwrap_or_else(|error| panic!("queue action failure: {error}"));
        let queued = match reporter
            .poll_failed_action(queued)
            .unwrap_or_else(|error| panic!("poll blocked action: {error}"))
        {
            ActionFailureDisposition::Pending(queued) => queued,
            other => panic!("expected pending, got {other:?}"),
        };

        let success = CheckedActionTerminalMembership::for_test(
            run,
            StableActionId::from_bytes([1; 32]),
            GlobalSequence::new(0),
            ActionTerminalMembershipOutcomeView::Succeeded,
            ContentDigest::from_bytes([0x92; 32]),
        );
        let terminal = reporter
            .prepare_action_terminal(&success)
            .unwrap_or_else(|error| panic!("prepare success terminal: {error}"));
        futures::executor::block_on(
            reporter.report(IssueSequenceUpdate::CheckedActionTerminal(terminal)),
        )
        .unwrap_or_else(|error| panic!("record success terminal: {error}"));

        let failure = match reporter
            .poll_failed_action(queued)
            .unwrap_or_else(|error| panic!("poll ready action: {error}"))
        {
            ActionFailureDisposition::TerminalActionReceipt(failure) => failure,
            other => panic!("expected terminal failure, got {other:?}"),
        };
        assert_eq!(failure.sequence(), GlobalSequence::new(1));

        let replay_issue = action_issue(1, 0);
        let replay = reporter
            .enqueue_failed_action(&evidence, replay_issue)
            .unwrap_or_else(|error| panic!("requeue identical failure: {error}"));
        let replay_failure = match reporter
            .poll_failed_action(replay)
            .unwrap_or_else(|error| panic!("replay terminal failure: {error}"))
        {
            ActionFailureDisposition::TerminalActionReceipt(failure) => failure,
            other => panic!("expected replay terminal failure, got {other:?}"),
        };
        assert_eq!(replay_failure.issue_id(), failure.issue_id());
        assert_eq!(reporter.summary().unwrap().total, 1);
    }

    #[test]
    fn failed_action_retry_replay_then_terminal_attempt_counts_each_identity_once() {
        let action_budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 97,
            max_bytes: QUEUE_CHARGE_BYTES + 96 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid action budget: {error}"));
        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x81; 32]));
        let policy = PreparedStreamingIssuePolicy::new([action_rule(
            "action_default",
            1,
            StreamingIssueDisposition::TerminalActionReceipt,
        )])
        .unwrap_or_else(|error| panic!("valid action policy: {error}"));
        let mut reporter = BudgetOwnedStreamingIssueReporter::new(run, policy, action_budget)
            .unwrap_or_else(|error| panic!("budget-owned reporter: {error}"));

        let first_issue = action_issue(0, 0);
        let first_evidence = CheckedActionFailureTerminalEvidence::for_test(
            run,
            first_issue
                .scope()
                .action_id()
                .unwrap_or_else(|| panic!("action ID")),
            GlobalSequence::new(0),
            ContentDigest::from_bytes([0xa0; 32]),
        );
        let first = reporter
            .enqueue_failed_action(&first_evidence, first_issue)
            .unwrap_or_else(|error| panic!("queue first attempt: {error}"));
        let retry = match reporter
            .poll_failed_action(first)
            .unwrap_or_else(|error| panic!("poll first attempt: {error}"))
        {
            ActionFailureDisposition::Retry(retry) => retry,
            other => panic!("expected retry, got {other:?}"),
        };
        assert_eq!(retry.retry_ordinal(), 0);

        let replay = reporter
            .enqueue_failed_action(&first_evidence, action_issue(0, 0))
            .unwrap_or_else(|error| panic!("requeue first attempt: {error}"));
        assert!(matches!(
            reporter
                .poll_failed_action(replay)
                .unwrap_or_else(|error| panic!("replay first decision: {error}")),
            ActionFailureDisposition::Retry(_)
        ));

        let second_issue = action_issue(0, 1);
        let second_evidence = CheckedActionFailureTerminalEvidence::for_test(
            run,
            second_issue
                .scope()
                .action_id()
                .unwrap_or_else(|| panic!("action ID")),
            GlobalSequence::new(0),
            ContentDigest::from_bytes([0xa1; 32]),
        );
        let second = reporter
            .enqueue_failed_action(&second_evidence, second_issue)
            .unwrap_or_else(|error| panic!("queue second attempt: {error}"));
        let terminal = match reporter
            .poll_failed_action(second)
            .unwrap_or_else(|error| panic!("poll second attempt: {error}"))
        {
            ActionFailureDisposition::TerminalActionReceipt(terminal) => terminal,
            other => panic!("expected terminal receipt, got {other:?}"),
        };
        assert_eq!(terminal.sequence(), GlobalSequence::new(0));
        assert_eq!(reporter.summary().unwrap().total, 2);

        let old_retry = reporter
            .enqueue_failed_action(&first_evidence, action_issue(0, 0))
            .unwrap_or_else(|error| panic!("requeue old attempt: {error}"));
        assert!(matches!(
            reporter
                .poll_failed_action(old_retry)
                .unwrap_or_else(|error| panic!("replay old retry: {error}")),
            ActionFailureDisposition::Retry(_)
        ));
        assert_eq!(reporter.summary().unwrap().total, 2);
    }

    #[test]
    fn action_backpressure_and_gap_closure_never_mint_terminal_identity() {
        let action_budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 65,
            max_bytes: QUEUE_CHARGE_BYTES + 64 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid action budget: {error}"));
        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x81; 32]));
        let rule = StreamingIssueThresholdRule::new(
            component("action_default"),
            StreamingIssueScopeKind::Action,
            StreamingIssueClass::Permanent,
            None,
            0,
            StreamingIssueDisposition::Backpressure,
            NonZeroU64::new(1),
        )
        .unwrap_or_else(|error| panic!("valid action rule: {error}"));
        let policy = PreparedStreamingIssuePolicy::new([rule])
            .unwrap_or_else(|error| panic!("valid action policy: {error}"));
        let mut reporter = BudgetOwnedStreamingIssueReporter::new(run, policy, action_budget)
            .unwrap_or_else(|error| panic!("budget-owned reporter: {error}"));

        let issue = action_issue(2, 0);
        let evidence = CheckedActionFailureTerminalEvidence::for_test(
            run,
            issue
                .scope()
                .action_id()
                .unwrap_or_else(|| panic!("action ID")),
            GlobalSequence::new(2),
            ContentDigest::from_bytes([0xa2; 32]),
        );
        let queued = reporter
            .enqueue_failed_action(&evidence, issue)
            .unwrap_or_else(|error| panic!("queue action failure: {error}"));
        let queued = match reporter
            .poll_failed_action(queued)
            .unwrap_or_else(|error| panic!("poll blocked action: {error}"))
        {
            ActionFailureDisposition::Pending(queued) => queued,
            other => panic!("expected pending, got {other:?}"),
        };

        let inventory = FrozenActionInventory::for_test(
            run,
            GlobalSequence::new(1),
            ContentDigest::from_bytes([0xa3; 32]),
            BTreeMap::new(),
        );
        let closure = reporter
            .prepare_no_more_actions_before(&inventory, GlobalSequence::new(1))
            .unwrap_or_else(|error| panic!("prepare action gap closure: {error}"));
        futures::executor::block_on(
            reporter.report(IssueSequenceUpdate::CheckedNoMoreActionsBefore(closure)),
        )
        .unwrap_or_else(|error| panic!("record action gap closure: {error}"));

        let backpressure = match reporter
            .poll_failed_action(queued)
            .unwrap_or_else(|error| panic!("poll ready action: {error}"))
        {
            ActionFailureDisposition::Backpressure(backpressure) => backpressure,
            other => panic!("expected backpressure, got {other:?}"),
        };
        assert!(backpressure.needs_admission_fence());
        assert_eq!(reporter.summary().unwrap().total, 1);
    }

    #[test]
    fn synchronous_action_enqueue_refuses_immediately_without_advancing_state() {
        let action_budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 5,
            max_bytes: QUEUE_CHARGE_BYTES + 64 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid action budget: {error}"));
        let held = action_budget
            .try_acquire(2, 0)
            .unwrap_or_else(|error| panic!("hold reporter capacity: {error}"));
        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x81; 32]));
        let policy = PreparedStreamingIssuePolicy::new([action_rule(
            "action_default",
            0,
            StreamingIssueDisposition::TerminalActionReceipt,
        )])
        .unwrap_or_else(|error| panic!("valid action policy: {error}"));
        let mut reporter =
            BudgetOwnedStreamingIssueReporter::new(run, policy, action_budget.clone())
                .unwrap_or_else(|error| panic!("budget-owned reporter: {error}"));
        let issue = action_issue(0, 0);
        let evidence = CheckedActionFailureTerminalEvidence::for_test(
            run,
            issue
                .scope()
                .action_id()
                .unwrap_or_else(|| panic!("action ID")),
            GlobalSequence::new(0),
            ContentDigest::from_bytes([0xa4; 32]),
        );

        assert!(matches!(
            reporter.enqueue_failed_action(&evidence, issue),
            Err(StreamingReliabilityError::StateBudget(_))
        ));
        assert_eq!(reporter.next_reporter_token, 0);
        assert!(reporter.pending_actions.is_empty());
        assert!(reporter.current_action_attempts.is_empty());
        assert_eq!(reporter.summary().unwrap().total, 0);

        drop(held);
        let queued = reporter
            .enqueue_failed_action(&evidence, action_issue(0, 0))
            .unwrap_or_else(|error| panic!("queue after capacity returns: {error}"));
        assert_eq!(queued.reporter_token, 0);
    }

    fn session_quarantine_policy() -> PreparedStreamingIssuePolicy {
        PreparedStreamingIssuePolicy::new([StreamingIssueThresholdRule::new(
            component("session_default"),
            StreamingIssueScopeKind::Session,
            StreamingIssueClass::Permanent,
            None,
            0,
            StreamingIssueDisposition::Quarantine,
            None,
        )
        .unwrap_or_else(|error| panic!("valid session rule: {error}"))])
        .unwrap_or_else(|error| panic!("valid session policy: {error}"))
    }

    fn session_quarantine_issue(
        run: StreamRunIdentity,
        input_domain: StreamingInputDomainIdentity,
        session: u8,
        position: u64,
    ) -> OrdinaryStreamingIssue {
        OrdinaryStreamingIssue::session(
            run,
            input_domain,
            StableSessionKey::from_bytes([session; 32]),
            StreamingIssueClass::Permanent,
            ContentDigest::from_bytes([0xb5; 32]),
            SourcePosition::new(position),
            0,
            ContentDigest::from_bytes([0xb6; 32]),
            OrdinaryStreamingFailure::Session(SessionCoordinatorError::session(
                SessionFailureCode::MissingPredecessor,
            )),
        )
        .unwrap_or_else(|error| panic!("valid session issue: {error}"))
    }

    fn quarantine_reporter_budget() -> StreamingResourceBudget {
        StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 65,
            max_bytes: QUEUE_CHARGE_BYTES + 64 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid reporter budget: {error}"))
    }

    fn quarantine_install_budget() -> StreamingResourceBudget {
        StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 16,
            max_bytes: 16 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid install budget: {error}"))
    }

    /// Seed one retained session-quarantine receipt and close its input domain.
    fn quarantine_seeded_reporter(
        run: StreamRunIdentity,
        input_domain: &StreamingInputDomainIdentity,
        session: u8,
        position: u64,
    ) -> (BudgetOwnedStreamingIssueReporter, ContentDigest) {
        let mut reporter = BudgetOwnedStreamingIssueReporter::new(
            run,
            session_quarantine_policy(),
            quarantine_reporter_budget(),
        )
        .unwrap_or_else(|error| panic!("budget-owned reporter: {error}"));
        let issue = session_quarantine_issue(run, input_domain.clone(), session, position);
        let issue_id = issue.issue_id();
        futures::executor::block_on(reporter.report(IssueSequenceUpdate::Issue(issue)))
            .unwrap_or_else(|error| panic!("retain session issue: {error}"));
        futures::executor::block_on(reporter.report(IssueSequenceUpdate::NoMoreBefore {
            input_domain: input_domain.clone(),
            through: SourcePosition::new(position),
        }))
        .unwrap_or_else(|error| panic!("advance session issue: {error}"));
        (reporter, issue_id)
    }

    /// Build the two-class export policy used by the recomputation tests.
    ///
    /// `Permanent` exhausts on the first trial; `Retryable` allows three
    /// retries. A tampered class therefore selects a different rule, which is the
    /// property the class-tampering test relies on.
    fn export_recomputation_policy() -> PreparedStreamingIssuePolicy {
        PreparedStreamingIssuePolicy::new([
            StreamingIssueThresholdRule::new(
                component("export_permanent"),
                StreamingIssueScopeKind::Export,
                StreamingIssueClass::Permanent,
                None,
                0,
                StreamingIssueDisposition::ExportIncomplete,
                None,
            )
            .unwrap_or_else(|error| panic!("valid permanent export rule: {error}")),
            StreamingIssueThresholdRule::new(
                component("export_retryable"),
                StreamingIssueScopeKind::Export,
                StreamingIssueClass::Retryable,
                None,
                3,
                StreamingIssueDisposition::ExportIncomplete,
                None,
            )
            .unwrap_or_else(|error| panic!("valid retryable export rule: {error}")),
        ])
        .unwrap_or_else(|error| panic!("valid export policy: {error}"))
    }

    /// Charge and wrap durable bytes for one restore trial.
    fn charged_bytes(budget: &StreamingResourceBudget, bytes: &[u8]) -> BudgetedBytes {
        let lease = futures::executor::block_on(budget.acquire(1, bytes.len()))
            .unwrap_or_else(|error| panic!("charge durable receipt: {error}"));
        BudgetedBytes::new(Bytes::copy_from_slice(bytes), lease)
            .unwrap_or_else(|error| panic!("valid durable receipt bytes: {error}"))
    }

    fn export_restore_budget() -> StreamingResourceBudget {
        StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 4,
            max_bytes: 32 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid restore budget: {error}"))
    }

    fn typed_error_action_reporter(
        budget: StreamingResourceBudget,
        exhausted: StreamingIssueDisposition,
    ) -> BudgetOwnedStreamingIssueReporter {
        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x81; 32]));
        let policy =
            PreparedStreamingIssuePolicy::new([action_rule("action_default", 0, exhausted)])
                .unwrap_or_else(|error| panic!("valid action policy: {error}"));
        BudgetOwnedStreamingIssueReporter::new(run, policy, budget)
            .unwrap_or_else(|error| panic!("budget-owned reporter: {error}"))
    }

    fn typed_error_action_evidence(
        issue: &OrdinaryStreamingIssue,
    ) -> CheckedActionFailureTerminalEvidence {
        CheckedActionFailureTerminalEvidence::for_test(
            issue.run,
            issue
                .scope()
                .action_id()
                .unwrap_or_else(|| panic!("action ID")),
            issue
                .order
                .global_sequence
                .unwrap_or_else(|| panic!("action sequence")),
            ContentDigest::from_bytes([0x91; 32]),
        )
    }

    #[test]
    fn missing_retained_action_attempt_returns_typed_error() {
        let budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 65,
            max_bytes: QUEUE_CHARGE_BYTES + 64 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid action budget: {error}"));
        let mut reporter = typed_error_action_reporter(
            budget.clone(),
            StreamingIssueDisposition::TerminalActionReceipt,
        );

        // An index entry whose reporter token no longer resolves to a retained
        // action: the corruption this test must report rather than panic on.
        let issue = action_issue(1, 0);
        let evidence = typed_error_action_evidence(&issue);
        let orphan_lease = reporter
            .budget
            .try_acquire(1, 0)
            .unwrap_or_else(|error| panic!("orphan attempt entry: {error}"));
        reporter.current_action_attempts.insert(
            GlobalSequence::new(1),
            CurrentActionAttempt {
                reporter_token: 4242,
                entry_lease: orphan_lease,
            },
        );
        assert!(!reporter.pending_actions.contains_key(&4242));

        let before = budget.snapshot();
        let error = reporter
            .enqueue_failed_action(&evidence, issue)
            .expect_err("stale current-attempt index must refuse");
        assert_eq!(error, StreamingReliabilityError::CorruptActionAttemptIndex);

        let after = budget.snapshot();
        assert_eq!(after.used_items, before.used_items);
        assert_eq!(after.used_bytes, before.used_bytes);
    }

    #[test]
    fn absent_current_attempt_returns_typed_error_and_keeps_lease() {
        let budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 65,
            max_bytes: QUEUE_CHARGE_BYTES + 64 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid action budget: {error}"));
        let mut reporter = {
            let mut reporter = typed_error_action_reporter(
                budget.clone(),
                StreamingIssueDisposition::TerminalActionReceipt,
            );
            let orphan_lease = reporter
                .budget
                .try_acquire(1, 0)
                .unwrap_or_else(|error| panic!("orphan attempt entry: {error}"));
            reporter.current_action_attempts.insert(
                GlobalSequence::new(1),
                CurrentActionAttempt {
                    reporter_token: 4242,
                    entry_lease: orphan_lease,
                },
            );
            reporter
        };
        let inventory = FrozenActionInventory::for_test(
            StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x81; 32])),
            GlobalSequence::new(1),
            ContentDigest::from_bytes([0xa3; 32]),
            BTreeMap::new(),
        );

        let before = budget.snapshot();
        let error = reporter
            .prepare_no_more_actions_before(&inventory, GlobalSequence::new(1))
            .expect_err("stale current-attempt index must refuse gap closure");
        assert_eq!(error, StreamingReliabilityError::CorruptActionAttemptIndex);

        // The refusal precedes the proof acquisition, so no lease is minted and
        // none can be leaked.
        let after = budget.snapshot();
        assert_eq!(after.used_items, before.used_items);
        assert_eq!(after.used_bytes, before.used_bytes);
    }

    #[test]
    fn undecided_action_without_pending_issue_returns_typed_error() {
        let budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 65,
            max_bytes: QUEUE_CHARGE_BYTES + 64 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid action budget: {error}"));
        let mut reporter = typed_error_action_reporter(
            budget.clone(),
            StreamingIssueDisposition::TerminalActionReceipt,
        );

        let issue = action_issue(0, 0);
        let evidence = typed_error_action_evidence(&issue);
        let queued = reporter
            .enqueue_failed_action(&evidence, issue)
            .unwrap_or_else(|error| panic!("queue action failure: {error}"));
        let token = queued.reporter_token;

        // Release the reservation exactly once, leaving an undecided entry with
        // no pending issue. The charge is already returned by the lease drop,
        // so a second release would be a double free.
        let entry = reporter
            .pending_actions
            .get_mut(&token)
            .unwrap_or_else(|| panic!("entry is retained"));
        assert!(entry.decision.is_none());
        drop(entry.pending.take());
        let after_release = budget.snapshot();

        let error = reporter
            .poll_failed_action(queued)
            .expect_err("missing reservation must refuse");
        assert_eq!(error, StreamingReliabilityError::MissingPendingActionIssue);

        // The entry is returned to the ledger, so its token stays addressable
        // and the current-trial index is still consistent.
        assert!(reporter.pending_actions.contains_key(&token));
        let settled = budget.snapshot();
        assert_eq!(settled.used_items, after_release.used_items);
        assert_eq!(settled.used_bytes, after_release.used_bytes);
    }

    #[test]
    fn refused_action_disposition_retains_its_pending_entry() {
        let budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 65,
            max_bytes: QUEUE_CHARGE_BYTES + 64 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid action budget: {error}"));
        // `Quarantine` is illegal for the Action scope, so `action_disposition`
        // refuses after the decision is recorded. `StreamingIssueThresholdRule::new`
        // rejects the pair, so the rule is built by struct literal.
        let rule = StreamingIssueThresholdRule {
            exhausted_disposition: StreamingIssueDisposition::Quarantine,
            ..copy_rule(&action_rule(
                "action_default",
                0,
                StreamingIssueDisposition::TerminalActionReceipt,
            ))
        };
        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x81; 32]));
        let policy = PreparedStreamingIssuePolicy::new([rule])
            .unwrap_or_else(|error| panic!("valid action policy: {error}"));
        let mut reporter = BudgetOwnedStreamingIssueReporter::new(run, policy, budget.clone())
            .unwrap_or_else(|error| panic!("budget-owned reporter: {error}"));

        let issue = action_issue(0, 0);
        let evidence = typed_error_action_evidence(&issue);
        let queued = reporter
            .enqueue_failed_action(&evidence, issue)
            .unwrap_or_else(|error| panic!("queue action failure: {error}"));
        let token = queued.reporter_token;

        let error = reporter
            .poll_failed_action(queued)
            .expect_err("illegal action disposition must refuse");
        assert_eq!(error, StreamingReliabilityError::IllegalDisposition);

        // A refused disposition keeps the entry retained, so its token stays
        // addressable and the current-trial index still resolves to it.
        assert!(reporter.pending_actions.contains_key(&token));
        assert_eq!(
            reporter
                .current_action_attempts
                .get(&GlobalSequence::new(0))
                .map(|attempt| attempt.reporter_token),
            Some(token)
        );
        // The refusal is stable: polling again reports the same typed error
        // from the retained decision rather than panicking.
        let repeat = reporter
            .poll_failed_action(QueuedActionFailure {
                reporter_token: token,
            })
            .expect_err("retained refusal repeats");
        assert_eq!(repeat, StreamingReliabilityError::IllegalDisposition);
    }

    #[test]
    fn queue_charge_matches_ring_buffer_capacity() {
        // Empirical check of the one std guarantee the charge rests on:
        // `VecDeque::with_capacity` promises *at least* the requested
        // capacity, so the reporter charges `queue.capacity()` after
        // construction rather than the requested constant. This asserts the
        // charge tracks the realized capacity whether or not std over-allocates.
        let queue: VecDeque<QueuedHandleIssue> = VecDeque::with_capacity(MAX_QUEUED_SUBMISSIONS);
        assert!(queue.capacity() >= MAX_QUEUED_SUBMISSIONS);

        let realized =
            super::super::budget::ring_buffer_bytes::<QueuedHandleIssue>(queue.capacity())
                .unwrap_or_else(|error| panic!("representable ring charge: {error}"));
        assert!(realized >= submission_queue_charge_bytes());

        let budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 8,
            max_bytes: QUEUE_CHARGE_BYTES + 4 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid budget: {error}"));
        let reporter = BudgetOwnedStreamingIssueReporter::new(
            StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x31; 32])),
            PreparedStreamingIssuePolicy::new([rule("record_default", None, 0)])
                .unwrap_or_else(|error| panic!("valid policy: {error}")),
            budget.clone(),
        )
        .unwrap_or_else(|error| panic!("budget-owned reporter: {error}"));

        // The queue is the reporter's only construction-time charge.
        assert_eq!(budget.snapshot().used_bytes, realized);
        assert_eq!(budget.snapshot().used_items, 1);
        drop(reporter);
        assert_eq!(budget.snapshot().used_bytes, 0);
        assert_eq!(budget.snapshot().used_items, 0);
    }

    #[test]
    fn oversized_component_id_allocation_cannot_bypass_the_charge() {
        // `String::shrink_to_fit` is documented as best-effort, so this asserts
        // the safety property directly — the charge is the retained capacity,
        // which always covers the length — rather than an exact shrink that the
        // allocator is free not to perform.
        let mut oversized = String::with_capacity(4096);
        oversized.push_str("component_id");
        let id = StreamingIssueComponentId::new(oversized)
            .unwrap_or_else(|error| panic!("valid component ID: {error}"));

        assert_eq!(id.as_str(), "component_id");
        assert!(id.retained_bytes() >= id.as_str().len());
        assert!(id.retained_bytes() <= 4096);
    }

    #[test]
    fn reporter_new_reports_budget_exhaustion() {
        let budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 8,
            max_bytes: 64,
        })
        .unwrap_or_else(|error| panic!("valid budget: {error}"));

        assert!(matches!(
            BudgetOwnedStreamingIssueReporter::new(
                StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x32; 32])),
                PreparedStreamingIssuePolicy::new([rule("record_default", None, 0)])
                    .unwrap_or_else(|error| panic!("valid policy: {error}")),
                budget.clone(),
            ),
            Err(StreamingReliabilityError::StateBudget(_))
        ));
        assert_eq!(budget.snapshot().used_bytes, 0);
        assert_eq!(budget.snapshot().used_items, 0);
    }

    #[test]
    fn ordered_map_entry_charge_matches_retained_entries() {
        let receipt_entry = receipt_entry_bytes()
            .unwrap_or_else(|error| panic!("representable receipt entry: {error}"));
        assert_eq!(
            receipt_entry,
            super::super::budget::ordered_map_entry_bytes::<ContentDigest, RetainedReceipt>()
                .unwrap_or_else(|error| panic!("representable entry: {error}"))
        );

        let frontier_entry = input_frontier_entry_bytes()
            .unwrap_or_else(|error| panic!("representable frontier entry: {error}"));
        assert_eq!(
            frontier_entry,
            super::super::budget::ordered_map_entry_bytes::<
                StreamingInputDomainIdentity,
                RetainedInputFrontier,
            >()
            .unwrap_or_else(|error| panic!("representable entry: {error}"))
        );
    }

    /// Build one reporter over a budget sized for the whole reserved-submission
    /// inventory these tests exercise.
    fn submission_test_reporter(
        max_items: usize,
        max_bytes: usize,
    ) -> (
        StreamingResourceBudget,
        BudgetOwnedStreamingIssueReporter,
        StreamingInputDomainIdentity,
    ) {
        let budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items,
            max_bytes,
        })
        .unwrap_or_else(|error| panic!("valid budget: {error}"));
        let policy = PreparedStreamingIssuePolicy::new([rule("record_default", None, 0)])
            .unwrap_or_else(|error| panic!("valid policy: {error}"));
        let reporter = BudgetOwnedStreamingIssueReporter::new(
            StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x11; 32])),
            policy,
            budget.clone(),
        )
        .unwrap_or_else(|error| panic!("budget-owned reporter: {error}"));
        let input_domain = StreamingInputDomainIdentity::new(
            ContentDigest::from_bytes([0x21; 32]),
            ImmutableObjectIdentity::from_bytes([0x20; 32]),
        );
        (budget, reporter, input_domain)
    }

    #[test]
    fn duplicate_reserved_submission_is_idempotent() {
        let (budget, mut reporter, input_domain) =
            submission_test_reporter(64, QUEUE_CHARGE_BYTES + 256 * 1024);
        let issue_id = record_issue().issue_id();
        futures::executor::block_on(reporter.report(IssueSequenceUpdate::Issue(record_issue())))
            .unwrap_or_else(|error| panic!("retain record issue: {error}"));
        futures::executor::block_on(reporter.report(IssueSequenceUpdate::NoMoreBefore {
            input_domain,
            through: SourcePosition::new(7),
        }))
        .unwrap_or_else(|error| panic!("classify record issue: {error}"));
        let classified = reporter
            .retained_outcome(&issue_id)
            .unwrap_or_else(|| panic!("classified receipt"));
        let settled_bytes = budget.snapshot().used_bytes;
        let settled_items = budget.snapshot().used_items;

        let handle = reporter.handle();
        assert!(matches!(
            futures::executor::block_on(handle.report(record_issue())),
            Ok(StreamingIssueReportStatus::Accepted)
        ));
        assert!(budget.snapshot().used_bytes > settled_bytes);

        reporter
            .drain_submission_queue()
            .unwrap_or_else(|error| panic!("drain replayed submission: {error}"));

        // The replay neither re-enters classification nor retains a second
        // receipt, and dropping its reservation returns the exact charge.
        assert_eq!(reporter.retained_outcome(&issue_id), Some(classified));
        assert_eq!(reporter.receipts.len(), 1);
        assert!(reporter.submission.queue.borrow().is_empty());
        assert_eq!(budget.snapshot().used_bytes, settled_bytes);
        assert_eq!(budget.snapshot().used_items, settled_items);
    }

    #[test]
    fn requeue_preserves_entry_lease_and_bounds_attempts() {
        let max_items = 64;
        let (budget, mut reporter, _input_domain) =
            submission_test_reporter(max_items, QUEUE_CHARGE_BYTES + 256 * 1024);
        let pending = reserve_pending_issue(&budget, record_issue())
            .unwrap_or_else(|error| panic!("reserve pending issue: {error}"));
        reporter
            .submission
            .queue
            .borrow_mut()
            .push_back(QueuedHandleIssue {
                pending,
                requeue_attempts: 0,
            });
        let reserved_bytes = budget.snapshot().used_bytes;
        let held = budget
            .try_acquire(max_items - budget.snapshot().used_items, 0)
            .unwrap_or_else(|error| panic!("hold remaining items: {error}"));

        assert!(matches!(
            reporter.drain_submission_queue(),
            Err(StreamingReliabilityError::StateBudget(_))
        ));
        {
            let queue = reporter.submission.queue.borrow();
            assert_eq!(queue.len(), 1);
            assert_eq!(
                queue
                    .front()
                    .unwrap_or_else(|| panic!("requeued submission"))
                    .requeue_attempts,
                1
            );
        }
        // The reservation went back with its lease intact, so a later drain can
        // retry against fresher headroom without a second charge.
        assert_eq!(budget.snapshot().used_bytes, reserved_bytes);

        reporter
            .submission
            .queue
            .borrow_mut()
            .front_mut()
            .unwrap_or_else(|| panic!("requeued submission"))
            .requeue_attempts = MAX_SUBMISSION_REQUEUE_ATTEMPTS;
        assert!(matches!(
            reporter.drain_submission_queue(),
            Err(StreamingReliabilityError::StateBudget(_))
        ));
        assert!(reporter.submission.queue.borrow().is_empty());
        assert!(budget.snapshot().used_bytes < reserved_bytes);
        drop(held);
    }

    #[test]
    fn submit_reserved_issue_without_source_position_returns_typed_error() {
        let (budget, mut reporter, _input_domain) =
            submission_test_reporter(64, QUEUE_CHARGE_BYTES + 256 * 1024);
        let mut pending = reserve_pending_issue(&budget, record_issue())
            .unwrap_or_else(|error| panic!("reserve pending issue: {error}"));
        // An adapter-minted fact can carry an input domain without the position
        // the scope constructors always set.
        pending.issue.order.source_position = None;
        let reserved_bytes = budget.snapshot().used_bytes;

        let Err((error, pending)) = reporter.submit_reserved_issue(pending) else {
            panic!("a positionless input-scoped fact must not classify");
        };

        assert!(matches!(
            error,
            StreamingReliabilityError::MissingInputSourcePosition
        ));
        assert!(reporter.pending_inputs.is_empty());
        // The unwind returned the intact lease rather than aborting the worker.
        assert_eq!(budget.snapshot().used_bytes, reserved_bytes);
        drop(pending);
        assert!(budget.snapshot().used_bytes < reserved_bytes);
    }

    #[test]
    fn queue_at_capacity_rejects_without_allocating() {
        let (budget, reporter, _input_domain) = submission_test_reporter(
            4 * MAX_QUEUED_SUBMISSIONS,
            QUEUE_CHARGE_BYTES + 8 * 1024 * 1024,
        );
        let handle = reporter.handle();
        for _ in 0..MAX_QUEUED_SUBMISSIONS {
            assert!(matches!(
                futures::executor::block_on(handle.report(record_issue())),
                Ok(StreamingIssueReportStatus::Accepted)
            ));
        }
        assert_eq!(
            reporter.submission.queue.borrow().len(),
            MAX_QUEUED_SUBMISSIONS
        );
        let full_bytes = budget.snapshot().used_bytes;
        let full_items = budget.snapshot().used_items;

        assert!(matches!(
            futures::executor::block_on(handle.report(record_issue())),
            Ok(StreamingIssueReportStatus::Backpressured)
        ));

        // The refused submission released its reservation, so backpressure
        // costs the shared budget nothing and never grows the ring buffer.
        assert_eq!(
            reporter.submission.queue.borrow().len(),
            MAX_QUEUED_SUBMISSIONS
        );
        assert_eq!(budget.snapshot().used_bytes, full_bytes);
        assert_eq!(budget.snapshot().used_items, full_items);
    }

    #[test]
    fn owner_drop_closes_endpoint_and_releases_queue_lease() {
        let (budget, reporter, _input_domain) =
            submission_test_reporter(64, QUEUE_CHARGE_BYTES + 256 * 1024);
        let handle = reporter.handle();
        assert!(matches!(
            futures::executor::block_on(handle.report(record_issue())),
            Ok(StreamingIssueReportStatus::Accepted)
        ));
        let queue_lease_bytes = reporter
            .submission
            .queue_lease
            .borrow()
            .as_ref()
            .map(BudgetLease::charged_bytes)
            .unwrap_or_else(|| panic!("live ring-buffer lease"));
        assert!(queue_lease_bytes >= submission_queue_charge_bytes());
        assert_ne!(budget.snapshot().used_bytes, 0);

        drop(reporter);

        // The queued reservation and the endpoint-parked ring-buffer lease both
        // return to the caller-supplied budget, which is shared with other
        // participants and must never be starved by a dead reporter.
        assert_eq!(budget.snapshot().used_items, 0);
        assert_eq!(budget.snapshot().used_bytes, 0);
        assert!(matches!(
            futures::executor::block_on(handle.report(record_issue())),
            Err(StreamingIssueReportError::Closed)
        ));
        assert_eq!(budget.snapshot().used_bytes, 0);
    }

    #[test]
    fn close_is_idempotent_and_reports_released_bytes() {
        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x81; 32]));
        let budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 64,
            max_bytes: QUEUE_CHARGE_BYTES + 256 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid budget: {error}"));
        let policy = PreparedStreamingIssuePolicy::new([action_rule(
            "action_default",
            4,
            StreamingIssueDisposition::TerminalActionReceipt,
        )])
        .unwrap_or_else(|error| panic!("valid action policy: {error}"));
        let mut reporter = BudgetOwnedStreamingIssueReporter::new(run, policy, budget.clone())
            .unwrap_or_else(|error| panic!("budget-owned reporter: {error}"));
        let queue_lease_bytes = reporter
            .submission
            .queue_lease
            .borrow()
            .as_ref()
            .map(BudgetLease::charged_bytes)
            .unwrap_or_else(|| panic!("live ring-buffer lease"));

        // An undecided retained action failure is exactly the owner-side state
        // a typed error path preserves rather than destroys. It is charged
        // against the same budget and must not be counted by the endpoint close.
        let issue = action_issue(0, 0);
        let evidence = CheckedActionFailureTerminalEvidence::for_test(
            run,
            issue
                .scope()
                .action_id()
                .unwrap_or_else(|| panic!("action ID")),
            GlobalSequence::new(0),
            ContentDigest::from_bytes([0xa4; 32]),
        );
        reporter
            .enqueue_failed_action(&evidence, issue)
            .unwrap_or_else(|error| panic!("retain action failure: {error}"));
        assert_eq!(reporter.pending_actions.len(), 1);

        let pending = reserve_pending_issue(&budget, record_issue())
            .unwrap_or_else(|error| panic!("reserve pending issue: {error}"));
        let queued_items = pending.reservation.charged_items();
        let queued_bytes = pending.reservation.charged_bytes();
        reporter
            .submission
            .queue
            .borrow_mut()
            .push_back(QueuedHandleIssue {
                pending,
                requeue_attempts: 0,
            });

        let accounting = reporter.close();

        assert_eq!(
            accounting,
            ReporterCloseAccounting {
                released_items: queued_items + 1,
                released_bytes: queued_bytes + queue_lease_bytes,
            }
        );
        assert!(!reporter.is_open());
        // The retained action failure is still charged: close is an endpoint
        // transition, not a ledger teardown, and its accounting says so.
        assert_ne!(budget.snapshot().used_bytes, 0);
        assert_eq!(reporter.pending_actions.len(), 1);
        assert_eq!(
            reporter
                .summary()
                .unwrap_or_else(|error| panic!("readable summary: {error}"))
                .total,
            0
        );

        assert_eq!(
            reporter.close(),
            ReporterCloseAccounting {
                released_items: 0,
                released_bytes: 0,
            }
        );

        drop(reporter);

        // Ordinary field drop releases the owner-retained charge the close
        // deliberately left alone, so the two paths together leak nothing.
        assert_eq!(budget.snapshot().used_items, 0);
        assert_eq!(budget.snapshot().used_bytes, 0);
    }

    #[test]
    fn submit_after_close_reports_closed_endpoint() {
        let (budget, mut reporter, _input_domain) =
            submission_test_reporter(64, QUEUE_CHARGE_BYTES + 256 * 1024);
        let handle = reporter.handle();
        assert!(reporter.is_open());

        reporter.close();

        assert!(!reporter.is_open());
        assert!(matches!(
            futures::executor::block_on(handle.report(record_issue())),
            Err(StreamingIssueReportError::Closed)
        ));
        assert!(matches!(
            futures::executor::block_on(
                reporter.report(IssueSequenceUpdate::Issue(record_issue()))
            ),
            Err(StreamingReliabilityError::ReporterClosed)
        ));
        // A refused submission on either side advances no ledger state and
        // charges nothing.
        assert_eq!(
            reporter
                .summary()
                .unwrap_or_else(|error| panic!("readable summary: {error}"))
                .total,
            0
        );
        assert!(reporter.receipts.is_empty());
        assert_eq!(budget.snapshot().used_items, 0);
        assert_eq!(budget.snapshot().used_bytes, 0);
    }

    /// Build one action-scoped reporter sized for a terminal plus a closure.
    fn gap_closure_reporter() -> (
        StreamRunIdentity,
        StreamingResourceBudget,
        BudgetOwnedStreamingIssueReporter,
    ) {
        let action_budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 65,
            max_bytes: QUEUE_CHARGE_BYTES + 64 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid action budget: {error}"));
        let run = StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x81; 32]));
        let policy = PreparedStreamingIssuePolicy::new([action_rule(
            "action_default",
            0,
            StreamingIssueDisposition::Backpressure,
        )])
        .unwrap_or_else(|error| panic!("valid action policy: {error}"));
        let reporter = BudgetOwnedStreamingIssueReporter::new(run, policy, action_budget.clone())
            .unwrap_or_else(|error| panic!("budget-owned reporter: {error}"));
        (run, action_budget, reporter)
    }

    /// Retain one succeeded terminal so a gap closure has covered membership.
    fn retain_succeeded_terminal(
        reporter: &mut BudgetOwnedStreamingIssueReporter,
        run: StreamRunIdentity,
        sequence: u64,
        membership_digest: [u8; 32],
    ) {
        let membership = CheckedActionTerminalMembership::for_test(
            run,
            StableActionId::from_bytes([u8::try_from(sequence).unwrap_or(0) + 1; 32]),
            GlobalSequence::new(sequence),
            ActionTerminalMembershipOutcomeView::Succeeded,
            ContentDigest::from_bytes(membership_digest),
        );
        let fact = reporter
            .prepare_action_terminal(&membership)
            .unwrap_or_else(|error| panic!("prepare terminal {sequence}: {error}"));
        futures::executor::block_on(
            reporter.report(IssueSequenceUpdate::CheckedActionTerminal(fact)),
        )
        .unwrap_or_else(|error| panic!("retain terminal {sequence}: {error}"));
    }

    /// Submit and classify one record issue, returning its retained identity.
    fn classify_record_issue(
        reporter: &mut BudgetOwnedStreamingIssueReporter,
        input_domain: StreamingInputDomainIdentity,
    ) -> ContentDigest {
        let issue_id = record_issue().issue_id();
        futures::executor::block_on(reporter.report(IssueSequenceUpdate::Issue(record_issue())))
            .unwrap_or_else(|error| panic!("retain record issue: {error}"));
        futures::executor::block_on(reporter.report(IssueSequenceUpdate::NoMoreBefore {
            input_domain,
            through: SourcePosition::new(7),
        }))
        .unwrap_or_else(|error| panic!("classify record issue: {error}"));
        issue_id
    }

    #[test]
    fn retained_receipt_is_compact_and_round_trips_through_materialization() {
        let (budget, mut reporter, input_domain) =
            submission_test_reporter(256, QUEUE_CHARGE_BYTES + 256 * 1024);
        let issue_id = classify_record_issue(&mut reporter, input_domain);
        let retained = reporter
            .retained_receipt(&issue_id)
            .unwrap_or_else(|| panic!("receipt is retained"));

        // The retained charge is exactly the canonical bytes: no parsed heap.
        assert_eq!(
            retained.encoded_charge_bytes(),
            retained.encoded_bytes().len()
        );

        let parsed = retained
            .materialize_parsed(&budget)
            .unwrap_or_else(|error| panic!("retained bytes strictly decode: {error}"));
        let receipt = parsed.receipt();
        assert_eq!(receipt.issue_id, issue_id);
        assert_eq!(receipt.disposition, retained.disposition());
        assert_eq!(receipt.scope.kind(), retained.scope_kind());
        assert_eq!(receipt.scope.action_id(), retained.action_id());
        assert_eq!(receipt.order.global_sequence, retained.global_sequence());

        // Re-encoding the materialized value reproduces the retained bytes.
        let reencoded =
            serde_json::to_vec(receipt).unwrap_or_else(|error| panic!("re-encode: {error}"));
        assert_eq!(reencoded.as_slice(), retained.encoded_bytes());

        // Dropping the materialization releases exactly its charge.
        let expected = parsed.charged_bytes();
        let held = budget.snapshot().used_bytes;
        drop(parsed);
        assert_eq!(budget.snapshot().used_bytes, held - expected);
    }

    #[test]
    fn materialized_receipt_disagreeing_with_its_facts_is_corrupt_state() {
        let (budget, mut reporter, input_domain) =
            submission_test_reporter(256, QUEUE_CHARGE_BYTES + 256 * 1024);
        let issue_id = classify_record_issue(&mut reporter, input_domain);
        let retained = reporter
            .retained_receipt(&issue_id)
            .unwrap_or_else(|| panic!("receipt is retained"));
        let encoded_bytes = retained.encoded_bytes().to_vec();
        // The classified disposition is the rule's exhausted disposition, so
        // `Retry` is guaranteed to disagree with the encoded receipt.
        assert_ne!(retained.disposition(), StreamingIssueDisposition::Retry);
        let mut facts = retained.facts;
        facts.disposition = StreamingIssueDisposition::Retry;

        let lease = budget
            .try_acquire(1, encoded_bytes.len())
            .unwrap_or_else(|error| panic!("charge tampered encoding: {error}"));
        let encoded = BudgetedBytes::new(Bytes::from(encoded_bytes), lease)
            .unwrap_or_else(|error| panic!("bind tampered encoding: {error}"));
        let tampered = BudgetOwnedStreamingIssueReceipt { facts, encoded };

        // Materialization revalidates the decoded identity against the retained
        // compact facts, so bytes and facts cannot silently diverge.
        let charged_before = budget.snapshot().used_bytes;
        assert!(matches!(
            tampered.materialize_parsed(&budget),
            Err(StreamingReliabilityError::CorruptCheckpointState)
        ));
        // The refused materialization released its whole transient bound.
        assert_eq!(budget.snapshot().used_bytes, charged_before);
    }

    #[test]
    fn advancing_a_new_input_frontier_charges_its_ordered_map_entry() {
        let (budget, mut reporter, input_domain) =
            submission_test_reporter(256, QUEUE_CHARGE_BYTES + 256 * 1024);
        let expected =
            input_frontier_entry_bytes().unwrap_or_else(|error| panic!("entry charge: {error}"));

        let before = budget.snapshot();
        reporter
            .advance_input_frontier(input_domain.clone(), SourcePosition::new(4))
            .unwrap_or_else(|error| panic!("frontier advances: {error}"));
        let after = budget.snapshot();
        assert_eq!(after.used_items - before.used_items, 1);
        assert_eq!(after.used_bytes - before.used_bytes, expected);

        // Advancing the same domain reuses the entry and charges nothing more.
        reporter
            .advance_input_frontier(input_domain, SourcePosition::new(9))
            .unwrap_or_else(|error| panic!("frontier advances again: {error}"));
        assert_eq!(budget.snapshot().used_items, after.used_items);
        assert_eq!(budget.snapshot().used_bytes, after.used_bytes);
    }

    #[test]
    fn frontier_entry_refusal_leaves_frontiers_unchanged() {
        let entry_bytes =
            input_frontier_entry_bytes().unwrap_or_else(|error| panic!("entry charge: {error}"));
        // Exactly one byte short of the frontier entry the advance needs.
        let (budget, mut reporter, input_domain) =
            submission_test_reporter(256, QUEUE_CHARGE_BYTES + entry_bytes - 1);

        let before = budget.snapshot();
        assert!(matches!(
            reporter.advance_input_frontier(input_domain, SourcePosition::new(4)),
            Err(StreamingReliabilityError::StateBudget(_))
        ));
        assert!(reporter.input_frontiers.is_empty());
        assert_eq!(budget.snapshot().used_bytes, before.used_bytes);
        assert_eq!(budget.snapshot().used_items, before.used_items);
    }

    #[test]
    fn submission_queue_is_charged_once_and_refuses_past_capacity() {
        let budget = StreamingResourceBudget::new(super::super::budget::BudgetLimits {
            max_items: 4096,
            max_bytes: 8 * 1024 * 1024,
        })
        .unwrap_or_else(|error| panic!("valid budget: {error}"));
        let empty = budget.snapshot();
        let reporter = BudgetOwnedStreamingIssueReporter::new(
            StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x11; 32])),
            PreparedStreamingIssuePolicy::new([rule("record_default", None, 0)])
                .unwrap_or_else(|error| panic!("valid policy: {error}")),
            budget.clone(),
        )
        .unwrap_or_else(|error| panic!("budget-owned reporter: {error}"));

        // Construction charges the fixed-capacity ring buffer exactly once.
        let constructed = budget.snapshot();
        assert_eq!(constructed.used_items - empty.used_items, 1);
        assert_eq!(
            constructed.used_bytes - empty.used_bytes,
            QUEUE_CHARGE_BYTES
        );

        let handle = reporter.handle();
        for index in 0..MAX_QUEUED_SUBMISSIONS {
            assert_eq!(
                futures::executor::block_on(handle.report(record_issue()))
                    .unwrap_or_else(|error| panic!("submission {index}: {error}")),
                StreamingIssueReportStatus::Accepted
            );
        }
        // A full queue is backpressure, not a budget failure, and the ring
        // buffer never grew past its single construction-time charge.
        assert_eq!(
            futures::executor::block_on(handle.report(record_issue()))
                .unwrap_or_else(|error| panic!("overflow submission: {error}")),
            StreamingIssueReportStatus::Backpressured
        );
        assert_eq!(
            reporter.submission.queue.borrow().len(),
            MAX_QUEUED_SUBMISSIONS
        );
    }

    #[test]
    fn classified_issue_charges_its_counter_entry_and_releases_everything_on_drop() {
        let (budget, mut reporter, input_domain) =
            submission_test_reporter(256, QUEUE_CHARGE_BYTES + 256 * 1024);
        let before = budget.snapshot();
        classify_record_issue(&mut reporter, input_domain);

        let key = reporter
            .counters
            .keys()
            .next()
            .unwrap_or_else(|| panic!("one counter key"))
            .clone();
        let counter_charge =
            counter_entry_bytes(&key).unwrap_or_else(|error| panic!("counter charge: {error}"));
        assert!(budget.snapshot().used_bytes - before.used_bytes >= counter_charge);

        // Every byte the reporter ever retained — queue, frontier entries,
        // counters, and receipts — is released when it drops, which can only
        // hold if all of them were charged in the first place.
        drop(reporter);
        assert_eq!(budget.snapshot().used_bytes, 0);
        assert_eq!(budget.snapshot().used_items, 0);
    }

    fn counter_key(
        issue: &OrdinaryStreamingIssue,
        rule_id: StreamingIssueComponentId,
    ) -> StreamingIssueCounterKey {
        let domain = match &issue.scope {
            StreamingIssueScope::Run => StreamingIssueCounterDomain::Run,
            StreamingIssueScope::Partition { input_domain, .. }
            | StreamingIssueScope::Record { input_domain, .. }
            | StreamingIssueScope::Session { input_domain, .. } => {
                StreamingIssueCounterDomain::Input(input_domain.clone())
            }
            StreamingIssueScope::Action { .. } => StreamingIssueCounterDomain::Action,
            StreamingIssueScope::Export { exporter_id } => StreamingIssueCounterDomain::Export {
                exporter_id: exporter_id.clone(),
            },
        };
        StreamingIssueCounterKey { domain, rule_id }
    }

    #[test]
    fn threshold_counts_are_deterministic_and_domain_local() {
        let policy = PreparedStreamingIssuePolicy::new(vec![
            rule("syntax", Some("syntax"), 1),
            rule("record_default", None, 0),
        ])
        .unwrap_or_else(|error| panic!("valid policy: {error}"));
        let issue = record_issue();
        let (first, first_receipt) = ordinary_decision(&policy, &issue, 0)
            .unwrap_or_else(|error| panic!("first decision: {error}"));
        let (second, second_receipt) = ordinary_decision(&policy, &issue, 1)
            .unwrap_or_else(|error| panic!("second decision: {error}"));
        assert_eq!(first.disposition, StreamingIssueDisposition::Retry);
        assert!(!first_receipt.is_exhausted);
        assert_eq!(second.disposition, StreamingIssueDisposition::Quarantine);
        assert!(second_receipt.is_exhausted);

        let key = counter_key(&issue, component("syntax"));
        assert_eq!(
            key.domain(),
            &StreamingIssueCounterDomain::Input(
                issue
                    .scope
                    .input_domain()
                    .unwrap_or_else(|| panic!("record domain"))
                    .clone()
            )
        );

        let action = OrdinaryStreamingIssue::action(
            *issue.run(),
            StableActionId::from_bytes([0x66; 32]),
            StreamingIssueClass::Permanent,
            ContentDigest::from_bytes([0x67; 32]),
            GlobalSequence::new(9),
            0,
            ContentDigest::from_bytes([0x68; 32]),
            OrdinaryStreamingFailure::Action(ActionExecutionError::action(
                ActionFailureCode::Endpoint,
            )),
        )
        .unwrap_or_else(|error| panic!("valid action issue: {error}"));
        assert_eq!(
            counter_key(&action, component("action_default")).domain(),
            &StreamingIssueCounterDomain::Action
        );
    }

    #[test]
    fn budget_failure_code_is_total_over_budget_error() {
        use super::super::budget::BudgetError;

        let cases = [
            (
                BudgetError::ZeroCapacity,
                StateBudgetFailureCode::ItemCapacity,
            ),
            (
                BudgetError::PermitCountTooLarge,
                StateBudgetFailureCode::ItemCapacity,
            ),
            (
                BudgetError::RequestExceedsCapacity,
                StateBudgetFailureCode::ByteCapacity,
            ),
            (
                BudgetError::CapacityUnavailable,
                StateBudgetFailureCode::ByteCapacity,
            ),
            (BudgetError::Closed, StateBudgetFailureCode::PermanentError),
            (
                BudgetError::CannotGrowLease,
                StateBudgetFailureCode::PermanentError,
            ),
            (
                BudgetError::InvalidFragmentItemCharge { charged_items: 3 },
                StateBudgetFailureCode::PermanentError,
            ),
            (
                BudgetError::ActionPayloadUndercharged {
                    required_bytes: 4,
                    retained_bytes: 1,
                },
                StateBudgetFailureCode::PermanentError,
            ),
            (
                BudgetError::AccountingOverflow,
                StateBudgetFailureCode::PermanentError,
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(budget_failure_code(error), expected);
            assert_eq!(
                state_budget_error(error),
                StreamingReliabilityError::StateBudget(expected)
            );
            assert_eq!(
                is_retryable_submission_error(&state_budget_error(error)),
                expected != StateBudgetFailureCode::PermanentError
            );
        }
    }
}
