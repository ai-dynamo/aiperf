// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `EvalRunRequestV2`: the strict execution request a foreground `aiperf eval
//! run|resume|regrade` parent sends its owned `--execute-eval-v2` child, plus
//! the session admission frames that bracket it.
//!
//! The envelope is a sibling of [`EvalRunEventV2`](crate::model::wire::eval_run::event) in
//! the protocol-v2 family, not a `BenchmarkRun` request and not protocol v3.
//! It lives here, beside the eval wire and identity types, rather than in
//! `aiperf_core::protocol`, whose closed request vocabulary is the benchmark
//! `RunRequestV2` and whose dependency boundary excludes eval payload
//! semantics.
//!
//! # What this request is
//!
//! `EvalRunRequestV2` is a dedicated strict execution DTO. It is **not** a
//! wrapper around authored config bytes and it is **not** `EvalRunConfig`
//! serialization: the authored document's own `Serialize` is a lossy
//! safe-persistence projection (it replaces phase maps and masks
//! credential-bearing values), and the raw authored bytes carry literals that
//! must never reach the protocol wire. The authored model lives in
//! `aiperf-eval-capture`, which depends on this crate, so the execution fields
//! below are this crate's own strict mirror of its secret-free field set; a
//! lowering test in the CLI crate is what keeps the two in lockstep.
//!
//! | Field | Meaning |
//! | --- | --- |
//! | `protocol_version` | Always [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`] |
//! | `session_id` | The parent-owned invocation identity derived for the run and echoed by every session, admission and terminal frame |
//! | `intent` | The requested public operation and, for a fresh run, the execution fields lowered from a config document or shortcut selection |
//! | `run_dir` | The admitted run root |
//! | `base` | The authored relative-path resolution root, independent of the child's working directory |
//! | `presentation` | The resolved `--ui` surface requirement |
//! | `web` | The resolved `--web` surface requirement |
//!
//! There is deliberately **no `route` field**. The child acquires the selected
//! inputs, resolves suite versus ordinary single trial versus retained
//! package-terminal behavior from acquired metadata and expanded membership,
//! and reports the resolved route in [`EvalRunPlannedV2`]. Public operation
//! intent is not a parent assertion of that execution route.
//!
//! `run_dir` and `base` are strings, not handles: neither substitutes for
//! no-follow reads, directory identity, locking or custody, all of which stay
//! with the reading side.
//!
//! # Secrets never cross this wire
//!
//! The private-input inventory is the authored material that is not proven
//! secret-free, and it is closed rather than heuristic:
//!
//! | Authored material | Why it is private |
//! | --- | --- |
//! | `agent.env`, `verifier.env`, CLI env-file values, resolved model credentials | Literal values, by phase and variable name |
//! | `endpoint_profiles[*].extra` | An open JSON object with no proven secret-free field contract |
//! | `endpoint_profiles[*].urls` | A URL can carry userinfo and query or fragment text |
//! | `dataset.kind: git` `repository` | A URL or path, taken whole rather than split |
//! | `dataset.repositories` | Its **keys** can be credential-bearing URLs, so a public key is already a disclosure |
//! | `agent.command` | Arbitrary argv is a concrete credential channel, not only its detected arguments |
//! | Original authored material | Retained-input provenance and preparation posture |
//!
//! Each is replaced by an explicit [`EvalRunPrivateInputRefV2`] whose value
//! travels only through the invocation-scoped private handoff, and each is restored to its exact authored value
//! before execution rather than masked or silently rewritten.
//!
//! This is why the module carries no `#[serde(skip)]` field and no
//! `serde_json::Value` field: masking after decode is not the mechanism the
//! boundary relies on, and an open blob would let a permissive nested value
//! smuggle a literal through an otherwise strict outer envelope.
//!
//! # The secret-free allowlist
//!
//! Everything authored is private by default; the table below is the complete
//! set of literals this wire admits, and a field that is not in it is not a
//! request field. The failure mode the inversion buys is "we proved this one",
//! not "we forgot one": an entry with no executable proof is marked **unproven**
//! rather than omitted, and the lowering-equivalence gate in `aiperf-eval-capture`
//! refuses to compile when an authored field is added without a classification.
//!
//! Proofs are named by their test in this crate unless the row says otherwise;
//! `gate` means `aiperf-eval-capture`'s registered `eval_execution_projection`
//! suite, whose `every_authored_field_lowers_reconstructs_and_compares` case
//! destructures every authored and wire struct without `..` and compares field
//! by field.
//!
//! | Field path or variant | Owner | Admitted domain | Projection | Validation rule | Executable proof |
//! | --- | --- | --- | --- | --- | --- |
//! | `protocol_version` | this crate | the single constant `2` | verbatim | equality with [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`] before the payload is interpreted | `unknown_schema_versions_are_refused` |
//! | `session_id` | parent invocation | one bounded name | verbatim | `validate_name`: non-empty, ≤ [`MAX_EVAL_RUN_ID_CHARS`], no control characters | `an_unsafe_token_or_name_is_refused` |
//! | `run_dir_ref`, `base_ref` | this crate, parent-minted | one opaque token each | verbatim; `run_dir_ref` absent for print-config synthesis | `validate_path` plus the required-or-refused [`EvalRunPrivateFieldV2::RunDir`]/[`EvalRunPrivateFieldV2::Base`] pairing | `an_unsafe_token_or_name_is_refused` |
//! | `intent.operation` | [`EvalRunOperationV2`] | closed enum, 3 tags | verbatim | [`EvalRunOperationV2::parse`] before the payload | `every_operation_and_route_spelling_parses_and_no_other_does` |
//! | `intent.source` | [`EvalRunAuthoredSourceV2`] | closed enum | verbatim | derived tag decode | `unknown_fields_and_unknown_tags_are_refused` |
//! | `intent.task_environment[]` | authored env file | variable **names** only | names verbatim; values private | `bind_environment_names` requires one `Environment { phase: task }` reference per name | gate; `the_handoff_restores_the_runtime_only_task_environment` |
//! | `execution.schema` | [`EvalRunSchemaV2`] | closed enum, 2 tags | verbatim | derived tag decode | `unknown_schema_versions_are_refused` |
//! | `execution.dataset.kind` | [`EvalRunDatasetV2`] | closed enum, 5 variants | verbatim | derived tag decode, then `bind_dataset_private_fields` binds each variant's own whole-field references | `the_boundary_refuses_a_frame_that_violates_the_contract`; gate |
//! | `dataset.harbor.fetch`, `dataset.harbor.visibility` | authored / [`EvalRunDatasetVisibilityV2`] | one bool, one closed enum | verbatim | derived tag decode | gate |
//! | `dataset.harbor.max_source_bytes`, `max_source_entries`, `selected_ordinals` | authored | finite bounded integers, ordinals optional | verbatim | authored numeric bounds; ordinals are indices, never authored text | gate |
//! | `dataset.openlab.tasks[]`, `dataset.harbor.tasks[]` | this crate, parent-minted | one opaque token per authored task | fresh `task-%04d` tokens; the ids private | `reconstruct_task_names` requires the private list length to equal the token count | gate |
//! | `endpoint_profiles` map keys | this crate, parent-minted | one opaque token per authored profile | fresh `profile-%04d` tokens; the ids private | `validate_path` on the token; [`EvalRunPrivateFieldV2::ProfileIds`] required and length-checked | gate |
//! | `endpoint_profiles[*].type` | [`EvalRunEndpointIdV2`] | closed enum, 3 tags | verbatim | derived tag decode; the adapter refuses an authored id outside the set | `every_operation_and_route_spelling_parses_and_no_other_does`; gate |
//! | `endpoint_profiles[*].streaming`, `use_legacy_max_tokens` | authored | one bool each | verbatim | none beyond the type | gate |
//! | `endpoint_profiles[*].api_key_env`, `bearer_token_env`, `headers_env` | authored | variable **names** only | names verbatim; values private | `validate_name`; `bind_profile_credentials` requires one credential reference per name | gate |
//! | `endpoint_profiles[*].auth_type` | [`aiperf_core::model::exchange::endpoint::EndpointAuthType`] | closed enum | verbatim | derived tag decode | gate |
//! | `endpoint_profiles[*].concurrency` | authored | optional bounded integer | verbatim | none beyond the type | gate |
//! | `agent.env[]` | authored | variable **names** only | names verbatim; values private | `bind_environment_names` requires one `Environment { phase: agent }` reference per name | gate |
//! | `agent.kind`, `agent.preset`, `agent.provider` | [`EvalRunAgentKindV2`] / [`EvalRunAgentPresetV2`] / [`EvalRunExternalAgentProviderV2`] | closed enums | verbatim | derived tag decode | gate |
//! | `agent.limits.*` | authored | finite bounded integers plus one bool | verbatim | authored numeric bounds | gate |
//! | `agent.sampling.temperature`, `agent.sampling.max_output_tokens` | authored | finite numbers, optional | verbatim | finite-number requirement at serialization | gate |
//! | `agent.delegation.*` | authored | finite bounded integers | verbatim | authored numeric bounds | gate |
//! | `agent.has_version` | this crate | one bool | presence marker | `bind_agent_fields` requires or refuses [`EvalRunPrivateFieldV2::AgentVersion`] | gate |
//! | `verifier.env[]` | authored | variable **names** only | names verbatim; values private | `bind_environment_names` requires one `Environment { phase: verifier }` reference per name | gate |
//! | `sandbox.force_build`, `sandbox.kubernetes`, `sandbox.offline_images` | authored | one bool each, the last optional | verbatim | `bind_sandbox_fields` binds each optional field's own reference | gate |
//! | `sandbox.backend`, `sandbox.verify`, `sandbox.verifier_egress` | [`EvalRunSandboxBackendV2`] / [`VerifyMode`] / [`VerifierEgress`] | closed enums | verbatim | derived tag decode | gate |
//! | `run.repetitions`, `run.seed`, `run.order`, `run.retry.*`, `run.concurrency.*`, `run.budgets.*`, `run.timeout_multipliers.*` | authored | finite bounded integers and closed enums | verbatim | authored numeric bounds; derived tag decode | gate |
//! | `capture.raw` | authored | one bool | verbatim | none beyond the type | gate |
//! | `presentation.ui` | [`EvalRunUiV2`] | closed enum | verbatim | derived tag decode | `every_intent_round_trips_through_its_encoded_request` |
//! | `presentation.is_explicit`, `web` | CLI resolution | one bool each | verbatim | none beyond the type; `web` is a surface requirement that grants the child no listener authority | `a_request_carries_no_route_field_and_no_open_json_field` |
//! | `planned.presenter.profiles[]` | authored profile ids | safe run-directory segments | verbatim, in plan order | the authored validator's `[A-Za-z0-9._-]+` segment rule | `a_planned_frame_round_trips_and_refuses_unknown_kinds`; gate |
//! | `planned.presenter.subtitle` | authored | **none** | **refused, not carried** | a populated subtitle is refused outright ([`EvalRunSessionError::UnprovenPresenterSubtitle`]); bounded text is not a disclosure proof, so omission is the required fail-closed behavior and the parent renders a generic local label instead | `a_presenter_subtitle_is_refused_until_its_projection_is_proven` |
//! | `planned.root_receipt.run_dir_ref` | this crate, parent-minted | one opaque token | verbatim, the same reference the request carried | `validate_path`; compared in full by [`EvalRunAdmissionV2::authorizes`] | `only_a_matching_acknowledgement_authorizes_execution` |
//! | `planned.root_receipt.disposition` | [`EvalRunRootDispositionV2`] | closed enum, 2 tags | verbatim | derived tag decode; compared by [`EvalRunAdmissionV2::authorizes`] | `only_a_matching_acknowledgement_authorizes_execution` |
//! | `planned.root_receipt.identity.kind` | [`EvalRunRootIdentityV2`] | closed enum, 2 tags (`unix`, `windows`) | verbatim | derived tag decode; no `unknown` arm exists | `both_root_identity_kinds_round_trip_and_are_compared` |
//! | `planned.root_receipt.identity.device`, `inode`, `volume_serial` | the platform's held handle | unsigned integers | verbatim | none beyond the type: these are handle-derived metadata, never a path, digest or nonce | `both_root_identity_kinds_round_trip_and_are_compared` |
//! | `planned.root_receipt.identity.file_id` | the platform's held handle | exactly 32 lowercase hex digits | verbatim | [`EvalRunRootIdentityV2::validate`] refuses any other width or spelling rather than normalizing it | `a_malformed_root_identity_is_refused` |
//! | `session_started.operation` | [`EvalRunOperationV2`] | closed enum, 3 tags | verbatim, echoed from the request | derived tag decode | `the_preparation_frames_round_trip_and_refuse_unknown_kinds` |
//! | `session_started.session_ordinal` | this crate | the single value `0` | verbatim | [`EvalRunSessionStartedV2::validate`] refuses any other ordinal | `the_preparation_frames_round_trip_and_refuse_unknown_kinds` |
//! | `preparation_phase.phase` | [`EvalRunPreparationPhaseKindV2`] | closed enum, 5 tags | verbatim | derived tag decode | `the_preparation_frames_round_trip_and_refuse_unknown_kinds` |
//! | `preparation_phase.phase_revision`, `preparation_progress.phase_revision`, `preparation_progress.revision` | this crate | unsigned counters | verbatim | monotonicity is a producer contract the parent enforces by discarding a regression, not a wire bound; the frame carries the value it observed | `the_preparation_frames_round_trip_and_refuse_unknown_kinds` |
//! | `preparation_progress.counters.scope` | [`EvalRunPreparationCountersV2`] | closed enum, 2 tags (`sources`, `images`) | verbatim | derived tag decode, then [`EvalRunPreparationProgressV2::validate`] refuses a scope that disagrees with the frame's `phase` | `a_preparation_counter_scope_must_match_its_phase` |
//! | `preparation_progress.counters.completed`, `prepared`, `reused`, `failed`, `total` | existing preparation callbacks | unsigned counters, `total` optional | verbatim | [`EvalRunPreparationCountersV2::validate`] refuses a known `total` below the checked completion sum; an unknown total stays absent rather than becoming a fabricated zero | `a_preparation_total_below_completion_is_refused` |
//! | `planned.plan_digest`, `planned.eval_run_id`, `planned.session_ordinal` | this crate | lowercase-hex SHA-256, derived run id, monotone ordinal | verbatim | digest shape, the `run-<digest>` identity rule and ordinal monotonicity | `a_planned_frame_round_trips_and_refuses_unknown_kinds` |
//! | `admission.*` | both sides | closed enum, digest, ordinal, route, complete root receipt | verbatim | [`EvalRunAdmissionV2::authorizes`] binds session, ordinal, route, digest **and the complete receipt**; an absent planned digest never authorizes, and a receipt that differs in reference, disposition or identity is a mismatch | `only_a_matching_acknowledgement_authorizes_execution` |
//! | `capabilities` map | this crate | closed capability and status vocabulary | verbatim | derived tag decode | `a_planned_frame_round_trips_and_refuses_unknown_kinds` |
//!
//! Nothing else is a request field. A key outside the table is an unknown field
//! and fails the strict decoder, which is what the "adding a literal back is
//! refused" cases in the boundary tests pin.
//!
//! # Strictness and bounds
//!
//! Every struct is `deny_unknown_fields`, every enum is closed and explicitly
//! tagged, `protocol_version` is checked before the payload is interpreted,
//! and unknown fields, unknown tags, unknown versions, unresolved or
//! mismatched private references and malformed input all fail closed.
//! Duplicate fields are refused by the derived decoders.
//!
//! The complete encoded request obeys [`MAX_EVAL_RUN_REQUEST_BYTES`], and the
//! bounded authoring ingress the parent reads before lowering obeys the same
//! bound; both account for envelope overhead. The private handoff carries its
//! own enforced byte and value bounds. Session frames are bounded by the
//! observation frame bound
//! ([`MAX_EVAL_RUN_EVENT_FRAME_BYTES`](crate::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES)),
//! which is reused rather than re-derived.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::model::wire::budget::BudgetPolicy;
use crate::model::wire::eval_run::event::{MAX_EVAL_RUN_ID_CHARS, MAX_EVAL_RUN_TEXT_CHARS};
use crate::model::wire::policy::{VerifierEgress, VerifyMode};

/// The only `protocol_version` this request and its session frames decode.
pub const EVAL_RUN_REQUEST_PROTOCOL_VERSION: u32 = 2;

/// Maximum encoded bytes of one complete initial `EvalRunRequestV2`, including
/// any framing overhead the transport adds.
///
/// This is the same house bound as the benchmark execution request
/// (`aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES`, 64 MiB): both the
/// bounded authoring ingress the parent reads before lowering and the complete
/// encoded request the child reads obey it. The constant is restated here
/// rather than imported because `aiperf-eval-execution` does not depend on the
/// CLI crate; a producer/consumer test asserts the two stay equal.
pub const MAX_EVAL_RUN_REQUEST_BYTES: usize = 64 * 1024 * 1024;

/// Bound on one path-like string (`run_dir`, `base`, a dataset path).
pub const MAX_EVAL_RUN_PATH_CHARS: usize = 4096;

/// The most private-input references one request may declare.
///
/// The handoff is invocation-scoped and bounded; an unbounded reference list
/// would let a request force unbounded handoff work.
pub const MAX_EVAL_RUN_PRIVATE_INPUTS: usize = 4096;

/// The most endpoint profiles one request may declare, matching the authored
/// suite's own A/B arm ceiling.
pub const MAX_EVAL_RUN_ENDPOINT_PROFILES: usize = 16;

/// The most bytes one bounded report/terminal document may carry.
pub const MAX_EVAL_RUN_DOCUMENT_BYTES: usize = 8 * 1024 * 1024;

/// The deepest object/array nesting one bounded report document may carry.
pub const MAX_EVAL_RUN_DOCUMENT_DEPTH: usize = 32;

/// The most characters of one bounded typed reason detail.
pub const MAX_EVAL_RUN_REASON_CHARS: usize = 512;

/// One foreground eval execution request.
///
/// Field order is the wire order the fixture pins; a producer that reorders or
/// renames a field fails the boundary test rather than a live consumer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunRequestV2 {
    /// Always [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`].
    pub protocol_version: u32,
    /// The parent-owned invocation identity this session echoes back on every
    /// session, admission and terminal frame. The parent derives it from the
    /// rest of the request rather than drawing entropy.
    ///
    /// It is an invocation identity only: not a eval run id, plan digest,
    /// journal generation, or permission to adopt a directory.
    pub session_id: String,
    /// The requested public operation and its lowered execution fields.
    pub intent: EvalRunIntentV2,
    /// An opaque private-binding reference to the admitted run root.
    ///
    /// The request carries **no literal path field**: the exact run location
    /// travels only in the out-of-band handoff, and the parent retains its own
    /// invocation-local binding table mapping this reference to the location it
    /// selected. Absent for print-config synthesis, which must not mint a
    /// placeholder job or root.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_dir_ref: Option<EvalRunTokenV2>,
    /// An opaque private-binding reference to the authored relative-path
    /// resolution base.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_ref: Option<EvalRunTokenV2>,
    /// The resolved `--ui` surface requirement.
    pub presentation: EvalRunPresentationV2,
    /// The resolved `--web` surface requirement.
    ///
    /// This is a surface requirement, not a listener, address, HTTP authority
    /// or runtime handle: the parent binds (or refuses) the listener before it
    /// spawns the child, and the child returns the config-derived web
    /// capabilities in [`EvalRunPlannedV2`].
    pub web: bool,
}

/// The requested public operation.
///
/// The tag is the operation the operator asked for; it is never an assertion
/// of the execution route the child resolves after acquisition.
/// One admitted run intent. A fresh intent carries the whole lowered
/// execution field set while a retained intent carries only its private
/// bindings; boxing would spread an allocation through every decode of a
/// short-lived request.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum EvalRunIntentV2 {
    /// A fresh run from a config document or shortcut selection.
    Run(EvalRunFreshIntentV2),
    /// Resume a retained run's journal.
    Resume(EvalRunRetainedIntentV2),
    /// Regrade a retained run's recorded evidence.
    Regrade(EvalRunRetainedIntentV2),
}

impl EvalRunIntentV2 {
    /// The operation's wire spelling.
    #[must_use]
    pub const fn operation(&self) -> EvalRunOperationV2 {
        match self {
            Self::Run(_) => EvalRunOperationV2::Run,
            Self::Resume(_) => EvalRunOperationV2::Resume,
            Self::Regrade(_) => EvalRunOperationV2::Regrade,
        }
    }

    /// The private-input references this intent declares.
    #[must_use]
    pub fn private_inputs(&self) -> &[EvalRunPrivateInputRefV2] {
        match self {
            Self::Run(intent) => &intent.private_inputs,
            Self::Resume(intent) | Self::Regrade(intent) => &intent.private_inputs,
        }
    }
}

/// A fresh opaque token the parent mints for one authored identifier.
///
/// Protocol metadata, never authored text: an authored profile id, task id or
/// label travels in the private handoff, and this token is what the wire uses
/// to link a reference to the field it binds. A token is bounded, non-empty and
/// free of control characters; nothing about it is derived from the authored
/// value.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EvalRunTokenV2(String);

impl EvalRunTokenV2 {
    /// Mint a token from its spelling.
    ///
    /// # Errors
    ///
    /// [`EvalRunRequestError::InvalidToken`] when the spelling is empty,
    /// oversized or holds control characters.
    pub fn new(value: impl Into<String>) -> Result<Self, EvalRunRequestError> {
        let value = value.into();
        if value.is_empty()
            || value.chars().count() > MAX_EVAL_RUN_ID_CHARS
            || value.chars().any(char::is_control)
        {
            return Err(EvalRunRequestError::InvalidToken);
        }
        Ok(Self(value))
    }

    /// The token's spelling.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The closed `operation` vocabulary of [`EvalRunIntentV2`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunOperationV2 {
    /// `aiperf eval run`.
    Run,
    /// `aiperf eval resume`.
    Resume,
    /// `aiperf eval regrade`.
    Regrade,
}

impl EvalRunOperationV2 {
    /// Every operation, in vocabulary order.
    pub const ALL: [Self; 3] = [Self::Run, Self::Resume, Self::Regrade];

    /// The exact wire spelling of this operation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::Resume => "resume",
            Self::Regrade => "regrade",
        }
    }

    /// Resolve a wire spelling, or `None` for an unknown operation.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.as_str() == value)
    }
}

/// A fresh run's lowered authored intent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunFreshIntentV2 {
    /// Which authored input this intent was lowered from.
    pub source: EvalRunAuthoredSourceV2,
    /// The execution fields lowered from that authored input.
    pub execution: EvalRunExecutionFieldsV2,
    /// The CLI env-file variable names whose values travel out-of-band.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub task_environment: Vec<String>,
    /// Every value of this invocation that must not cross the wire.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub private_inputs: Vec<EvalRunPrivateInputRefV2>,
}

/// A retained run's intent: resume or regrade.
///
/// A retained run's execution fields are the retained plan's, read by the
/// child from `run_dir`; the request therefore carries no fresh execution
/// fields and no route. What it does carry is the private input the child
/// needs to rebind the retained run's sources and verifier exactly as the
/// original invocation resolved them, rather than silently planning a new run
/// from the lossy safe-persistence projection the plan records.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunRetainedIntentV2 {
    /// Which authored input the retained run was originally lowered from.
    pub source: EvalRunAuthoredSourceV2,
    /// The CLI env-file variable names whose values travel out-of-band.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub task_environment: Vec<String>,
    /// Every value of this invocation that must not cross the wire.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub private_inputs: Vec<EvalRunPrivateInputRefV2>,
}

/// Which authored input an intent was lowered from.
///
/// Provenance only: both inputs lower to the same
/// [`EvalRunExecutionFieldsV2`], and the child resolves the same route from
/// either. It is carried so the child's diagnostics and refusals can name the
/// authored form without reading the private handoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunAuthoredSourceV2 {
    /// A strict `aiperf.eval/1` or `aiperf.eval/2` document.
    Document,
    /// Shortcut flags resolved into the same execution fields.
    Shortcut,
}

/// The execution fields lowered from an authored input.
///
/// This mirrors the secret-free field set of the authored `aiperf.eval/1` /
/// `aiperf.eval/2` document. Two authored leaves are deliberately absent
/// because their values travel out-of-band and are declared as
/// [`EvalRunPrivateInputRefV2`]s instead: every `agent.env` and `verifier.env`
/// value, and every `endpoint_profiles[*].extra` open JSON object. The
/// remaining environment fields carry variable **names** only — a name is not
/// a secret, and the child needs it to look the value up in the handoff.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunExecutionFieldsV2 {
    /// The authored schema tag.
    pub schema: EvalRunSchemaV2,
    /// The task source selection.
    pub dataset: EvalRunDatasetV2,
    /// Endpoint profiles by opaque token, in stable key order.
    ///
    /// The authored run-local profile ids are private handoff material; the
    /// token is only the protocol linkage.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub endpoint_profiles: BTreeMap<EvalRunTokenV2, EvalRunEndpointProfileV2>,
    /// The agent selection.
    pub agent: EvalRunAgentV2,
    /// Run-level verifier settings.
    #[serde(default, skip_serializing_if = "EvalRunVerifierV2::is_empty")]
    pub verifier: EvalRunVerifierV2,
    /// The task sandbox.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox: Option<EvalRunSandboxV2>,
    /// The suite section. Its presence makes a Harbor document a suite even
    /// with one member.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<EvalRunRunSectionV2>,
    /// The capture section.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture: Option<EvalRunCaptureV2>,
}

/// The authored schema tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvalRunSchemaV2 {
    /// `aiperf.eval/1` — current-time Docker semantics.
    #[serde(rename = "aiperf.eval/1")]
    V1,
    /// `aiperf.eval/2` — ready-time budgets and explicit Kubernetes.
    #[serde(rename = "aiperf.eval/2")]
    V2,
}

/// The dataset section, strictly tagged by `kind`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EvalRunDatasetV2 {
    /// One ordinary task directory.
    ///
    /// Its path is private handoff material
    /// ([`EvalRunPrivateFieldV2::DatasetPath`]).
    Local,
    /// One ordinary task package at an immutable Git commit.
    ///
    /// Its repository, revision and path are private handoff material.
    Git,
    /// One inline instruction task.
    ///
    /// The authored prose is private handoff material, so this variant carries
    /// no field: the `kind` tag identifies the selection and the
    /// [`EvalRunPrivateInputRefV2::DatasetInstruction`] reference declares the
    /// text.
    Instruction,
    /// Live Open Lab overlay tasks.
    Openlab {
        /// Opaque references to the exact suite-local live task ids, in
        /// authored order; the ids themselves travel privately.
        tasks: Vec<EvalRunTokenV2>,
    },
    /// Members of an existing executable V1 or acquired-subset V2 Harbor lock.
    Harbor {
        /// Explicitly allow network Git fetching at the exact locked commits.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        fetch: bool,
        /// Aggregate source byte budget.
        #[serde(default = "default_source_byte_budget")]
        max_source_bytes: u64,
        /// Aggregate source entry budget.
        #[serde(default = "default_source_entry_budget")]
        max_source_entries: usize,
        /// Task identity disclosure in shareable reports and exports.
        #[serde(
            default,
            skip_serializing_if = "EvalRunDatasetVisibilityV2::is_private"
        )]
        visibility: EvalRunDatasetVisibilityV2,
        /// Opaque references to the ordered selected member names; the names
        /// themselves travel privately.
        tasks: Vec<EvalRunTokenV2>,
        /// Exact existing lock ordinals when names cannot represent a sampled
        /// subset.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        selected_ordinals: Option<Vec<u32>>,
    },
}

const fn default_source_byte_budget() -> u64 {
    u64::MAX
}

const fn default_source_entry_budget() -> usize {
    usize::MAX
}

/// Whether task identities may appear verbatim in shareable artifacts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunDatasetVisibilityV2 {
    /// Task identities are rendered as run-keyed hashes.
    #[default]
    Private,
    /// Task identities are public and may be printed verbatim.
    Public,
}

impl EvalRunDatasetVisibilityV2 {
    /// Whether this is the private default.
    #[must_use]
    pub const fn is_private(&self) -> bool {
        matches!(self, Self::Private)
    }
}

/// The sandbox section.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunSandboxV2 {
    /// Build the authored environment even when Harbor declares a prebuilt image.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub force_build: bool,
    /// Whether explicit Kubernetes placement was authored, admitted only under
    /// `aiperf.eval/2`. Its fields are private handoff material.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub kubernetes: bool,
    /// Task backend.
    #[serde(default, skip_serializing_if = "EvalRunSandboxBackendV2::is_auto")]
    pub backend: EvalRunSandboxBackendV2,
    /// Verification mode.
    #[serde(default)]
    pub verify: VerifyMode,
    /// The verifier's network mode.
    #[serde(default)]
    pub verifier_egress: VerifierEgress,
    /// The run's offline image posture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offline_images: Option<bool>,
}

/// The supported task sandbox backends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunSandboxBackendV2 {
    /// Select Docker for ordinary task directories.
    #[default]
    Auto,
    /// Explicit Docker selection.
    Docker,
    /// Explicit Kubernetes task pods, without a Docker fallback.
    Kubernetes,
}

impl EvalRunSandboxBackendV2 {
    /// Whether this is the auto default.
    #[must_use]
    pub const fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }
}

/// One endpoint profile entry.
///
/// Every credential-bearing field here carries a variable **name**; the value
/// is never a field of this type. Two authored leaves are absent entirely and
/// are declared as [`EvalRunPrivateInputRefV2`] references instead: the
/// profile's ordered `urls` (a URL can carry userinfo) and its open `extra`
/// body object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunEndpointProfileV2 {
    /// Canonical streamed agent endpoint: `chat`, `responses`, or `messages`.
    ///
    /// A closed vocabulary, closed here as well as in the authored model: a
    /// wire `String` would put the domain's enforcement entirely on the
    /// producer, which is exactly the default-literal copy this contract
    /// refuses.
    #[serde(rename = "type", default)]
    pub endpoint_id: EvalRunEndpointIdV2,
    /// Response framing.
    pub streaming: bool,
    /// Use `max_tokens` instead of `max_completion_tokens` when a cap is authored.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub use_legacy_max_tokens: bool,
    /// Environment variable **name** holding the endpoint credential.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// Explicit Messages credential mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_type: Option<aiperf_core::model::exchange::endpoint::EndpointAuthType>,
    /// Host environment variable **name** holding the Messages bearer token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bearer_token_env: Option<String>,
    /// Environment-backed provider headers: header name to variable **name**.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers_env: BTreeMap<String, String>,
    /// The profile's model concurrency in a suite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<u32>,
}

/// The closed `type` vocabulary of one endpoint profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunEndpointIdV2 {
    /// The OpenAI chat-completions shape.
    #[default]
    Chat,
    /// The OpenAI responses shape.
    Responses,
    /// The Anthropic messages shape.
    Messages,
}

impl EvalRunEndpointIdV2 {
    /// Every endpoint id, in vocabulary order.
    pub const ALL: [Self; 3] = [Self::Chat, Self::Responses, Self::Messages];

    /// The exact wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Responses => "responses",
            Self::Messages => "messages",
        }
    }

    /// Resolve a wire spelling, or `None` for an unknown endpoint id.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|id| id.as_str() == value)
    }
}

/// The agent section.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunAgentV2 {
    /// Run-level task command environment override variable **names**.
    ///
    /// The values are declared as
    /// [`EvalRunPrivateInputRefV2::Environment`] references in the
    /// [`EvalRunPrivatePhaseV2::Agent`] phase.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub env: Vec<String>,
    /// Agent kind: the native ToolLoop runner or an external command.
    pub kind: EvalRunAgentKindV2,
    /// Preset id (`kind: native`; required there).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<EvalRunAgentPresetV2>,
    /// Session limits.
    #[serde(default)]
    pub limits: EvalRunLimitsV2,
    /// Sampling policy (`kind: native`; required there).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<EvalRunSamplingV2>,
    /// Delegation policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delegation: Option<EvalRunDelegationV2>,
    /// The external agent provider (`kind: external`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<EvalRunExternalAgentProviderV2>,
    /// Whether an installed-provider version or channel was authored; its
    /// value is private handoff material.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub has_version: bool,
}

/// The agent kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunAgentKindV2 {
    /// The native ToolLoop runner.
    Native,
    /// A third-party agent command run inside the trial's task container.
    External,
}

/// The preset ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EvalRunAgentPresetV2 {
    /// The deterministic environment-free echo loop.
    Echo,
    /// The AIPerf shell agent preset, v1.
    AiperfShellV1,
    /// The AIPerf shell agent preset with the `str_replace_editor` tool, v1.
    AiperfShellEditorV1,
}

/// The external agent provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EvalRunExternalAgentProviderV2 {
    /// OpenAI's Codex CLI.
    Codex,
    /// Anthropic's Claude Code CLI.
    ClaudeCode,
    /// The Pi coding agent.
    Pi,
}

/// The limits section.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunLimitsV2 {
    /// Planned model calls (`kind: native`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_calls: Option<u32>,
    /// Wall-clock session limit in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_time_seconds: Option<f64>,
    /// Per-command timeout in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command_timeout_seconds: Option<f64>,
    /// Context-window size in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_tokens: Option<u32>,
    /// Harbor `enable_summarize`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_summarize: Option<bool>,
    /// Harbor `proactive_summarization_threshold`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proactive_summarization_threshold: Option<u32>,
    /// Per-representation response allocation envelope in charged bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_allocation_bytes: Option<u32>,
    /// How many `Shared` tool calls one turn may run concurrently.
    ///
    /// A comparability input, not a free knob: it serializes into the started
    /// record's limits and the suite score-comparability key, so the child that
    /// executes the run must receive the authored value. Dropping it here would
    /// silently execute an authored concurrency above one at the serial
    /// default. Absent means the serial default, like every other optional
    /// limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_parallel_tool_calls: Option<u32>,
}

/// The sampling section.
///
/// Both fields are required and may be authored `null`; an absent field is
/// refused rather than defaulted, matching the authored document's rule that
/// every sampling field is authored explicitly with `null` selecting the
/// server default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunSamplingV2 {
    /// Authored temperature; explicit null uses the server default.
    #[serde(deserialize_with = "required_nullable")]
    pub temperature: Option<f64>,
    /// Authored output cap; explicit null omits the request cap.
    #[serde(deserialize_with = "required_nullable")]
    pub max_output_tokens: Option<u32>,
}

fn required_nullable<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

/// The delegation section.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunDelegationV2 {
    /// Maximum delegation depth below the root session.
    pub max_depth: u32,
    /// Maximum simultaneously live children per session.
    pub max_live: u32,
    /// Maximum children per session over its lifetime.
    pub max_total: u32,
    /// Model calls each child requests.
    pub child_model_calls: u32,
}

/// Run-level verifier settings.
///
/// Only the environment variable **names** appear here; the values are
/// declared as [`EvalRunPrivateInputRefV2::Environment`] references in the
/// [`EvalRunPrivatePhaseV2::Verifier`] phase, so the same variable can retain
/// a different Agent value.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunVerifierV2 {
    /// Verifier environment variable names.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub env: Vec<String>,
}

impl EvalRunVerifierV2 {
    /// Whether no verifier environment was authored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.env.is_empty()
    }
}

/// The suite section.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunRunSectionV2 {
    /// Repetitions of every `(task, profile)` trial.
    #[serde(default = "default_repetitions")]
    pub repetitions: u32,
    /// The repetition order.
    #[serde(default)]
    pub order: EvalRunRunOrderV2,
    /// Seeds the deterministic task shuffle.
    #[serde(default)]
    pub seed: u64,
    /// Infrastructure retry policy.
    #[serde(default)]
    pub retry: EvalRunRetryV2,
    /// Pool sizes.
    #[serde(default)]
    pub concurrency: EvalRunConcurrencyV2,
    /// Versioned provision/execution charging policy (`aiperf.eval/2` only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budgets: Option<EvalRunBudgetV2>,
    /// Harbor phase timeout scaling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_multipliers: Option<EvalRunTimeoutMultipliersV2>,
}

const fn default_repetitions() -> u32 {
    1
}

/// The repetition order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunRunOrderV2 {
    /// Repetition-major, seeded task shuffle, then every profile.
    #[default]
    Interleaved,
}

/// The infrastructure retry policy.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunRetryV2 {
    /// Trials one repetition may consume.
    #[serde(default = "default_max_trials")]
    pub max_trials: u32,
    /// Physical tries within one logical model call, including the first.
    #[serde(default = "default_model_call_max_attempts")]
    pub model_call_max_attempts: std::num::NonZeroU32,
}

impl Default for EvalRunRetryV2 {
    fn default() -> Self {
        Self {
            max_trials: default_max_trials(),
            model_call_max_attempts: default_model_call_max_attempts(),
        }
    }
}

const fn default_max_trials() -> u32 {
    3
}

fn default_model_call_max_attempts() -> std::num::NonZeroU32 {
    // Three physical tries matches the finite call-entrypoint bound.
    std::num::NonZeroU32::new(3).unwrap_or(std::num::NonZeroU32::MIN)
}

/// The scheduler's pools.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunConcurrencyV2 {
    /// Concurrent trials (the worker pool).
    #[serde(default)]
    pub trials: EvalRunPoolSizeV2,
    /// Concurrent verifications, a separate pool.
    #[serde(default)]
    pub verifiers: EvalRunPoolSizeV2,
    /// Concurrent image builds and environment opens.
    #[serde(default = "default_docker_ops")]
    pub docker_ops: u32,
}

impl Default for EvalRunConcurrencyV2 {
    fn default() -> Self {
        Self {
            trials: EvalRunPoolSizeV2::Auto,
            verifiers: EvalRunPoolSizeV2::Auto,
            docker_ops: default_docker_ops(),
        }
    }
}

const fn default_docker_ops() -> u32 {
    8
}

/// A pool size: `auto` or an explicit positive count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvalRunPoolSizeV2 {
    /// Sized from the host.
    #[default]
    Auto,
    /// An explicit positive size.
    Fixed(u32),
}

impl Serialize for EvalRunPoolSizeV2 {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => serializer.serialize_str("auto"),
            Self::Fixed(size) => serializer.serialize_u32(*size),
        }
    }
}

impl<'de> Deserialize<'de> for EvalRunPoolSizeV2 {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Name(String),
            Size(u32),
        }
        match Raw::deserialize(deserializer)? {
            Raw::Name(name) if name == "auto" => Ok(Self::Auto),
            Raw::Name(name) => Err(serde::de::Error::custom(format!(
                "pool size must be \"auto\" or a positive integer, not {name:?}"
            ))),
            Raw::Size(size) => Ok(Self::Fixed(size)),
        }
    }
}

/// Optional ready-time budget overrides.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunBudgetV2 {
    /// Explicit policy; omitted under the new schema means `ready_v2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<BudgetPolicy>,
    /// Separate quota/scheduler admission allowance in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admission_wait_seconds: Option<f64>,
    /// Agent environment startup allowance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_provision_seconds: Option<f64>,
    /// Fresh-verifier startup allowance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_provision_seconds: Option<f64>,
}

/// Harbor phase timeout scaling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunTimeoutMultipliersV2 {
    /// Fallback multiplier for every phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub general: Option<f64>,
    /// Agent execution override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<f64>,
    /// Verifier execution override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<f64>,
    /// Installed-agent setup override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_setup: Option<f64>,
    /// Environment build override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment_build: Option<f64>,
}

/// The capture section.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunCaptureV2 {
    /// The native client raw-capture lane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<bool>,
}

/// The phase whose value a private-input reference binds.
///
/// The phase is part of the binding identity so the same variable name can
/// retain a different Agent and Verifier value, and so a reference can never
/// be satisfied by another phase's value or by an ambient fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunPrivatePhaseV2 {
    /// `agent.env`.
    Agent,
    /// `verifier.env`.
    Verifier,
    /// The CLI env-file `task_environment`.
    Task,
    /// A resolved model credential named by a profile's `*_env` field.
    Credential,
}

impl EvalRunPrivatePhaseV2 {
    /// The exact wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::Verifier => "verifier",
            Self::Task => "task",
            Self::Credential => "credential",
        }
    }
}

/// One authored field that is private by default.
///
/// The frozen contract is default-private: a field is on the wire only when an
/// explicit allowlist entry proves its restricted projection safe. Everything
/// else is named here exactly, so the lowering gate can classify every authored
/// field and an unclassified one fails it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunPrivateFieldV2 {
    /// The admitted run root's exact authored string.
    RunDir,
    /// The authored relative-path resolution root's exact string.
    Base,
    /// `dataset.path` of a local task directory.
    DatasetPath,
    /// `dataset.revision` of a Git package.
    DatasetGitRevision,
    /// `dataset.path` of a Git package.
    DatasetGitPath,
    /// `dataset.overlay` of an Open Lab overlay.
    DatasetOpenlabOverlay,
    /// `dataset.lock` of a Harbor dataset.
    DatasetHarborLock,
    /// The ordered selected member names of a Harbor or Open Lab dataset.
    DatasetTasks,
    /// `sandbox.extra_docker_compose`.
    SandboxExtraDockerCompose,
    /// `sandbox.workdir`.
    SandboxWorkdir,
    /// `sandbox.image_ledger`.
    SandboxImageLedger,
    /// `sandbox.source_cache`.
    SandboxSourceCache,
    /// `sandbox.kubernetes.context`.
    KubernetesContext,
    /// `sandbox.kubernetes.namespace`.
    KubernetesNamespace,
    /// `sandbox.kubernetes.prepared_images`.
    KubernetesPreparedImages,
    /// `sandbox.kubernetes.image_pull_secrets`.
    KubernetesImagePullSecrets,
    /// `sandbox.kubernetes.helper`.
    KubernetesHelper,
    /// `sandbox.kubernetes.dind_image`.
    KubernetesDindImage,
    /// `sandbox.kubernetes.image_publication.repository`.
    KubernetesImagePublicationRepository,
    /// `sandbox.kubernetes.image_publication.credentials`.
    KubernetesImagePublicationCredentials,
    /// `agent.model_binding`.
    AgentModelBinding,
    /// `agent.version`.
    AgentVersion,
    /// The ordered authored endpoint-profile ids the wire tokens stand for.
    ProfileIds,
}

impl EvalRunPrivateFieldV2 {
    /// Every privately carried field, in vocabulary order.
    pub const ALL: [Self; 23] = [
        Self::RunDir,
        Self::Base,
        Self::DatasetPath,
        Self::DatasetGitRevision,
        Self::DatasetGitPath,
        Self::DatasetOpenlabOverlay,
        Self::DatasetHarborLock,
        Self::DatasetTasks,
        Self::SandboxExtraDockerCompose,
        Self::SandboxWorkdir,
        Self::SandboxImageLedger,
        Self::SandboxSourceCache,
        Self::KubernetesContext,
        Self::KubernetesNamespace,
        Self::KubernetesPreparedImages,
        Self::KubernetesImagePullSecrets,
        Self::KubernetesHelper,
        Self::KubernetesDindImage,
        Self::KubernetesImagePublicationRepository,
        Self::KubernetesImagePublicationCredentials,
        Self::AgentModelBinding,
        Self::AgentVersion,
        Self::ProfileIds,
    ];

    /// The exact authored field path this names.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RunDir => "run_dir",
            Self::Base => "base",
            Self::DatasetPath => "dataset.path",
            Self::DatasetGitRevision => "dataset.revision",
            Self::DatasetGitPath => "dataset.git_path",
            Self::DatasetOpenlabOverlay => "dataset.overlay",
            Self::DatasetHarborLock => "dataset.lock",
            Self::DatasetTasks => "dataset.tasks",
            Self::SandboxExtraDockerCompose => "sandbox.extra_docker_compose",
            Self::SandboxWorkdir => "sandbox.workdir",
            Self::SandboxImageLedger => "sandbox.image_ledger",
            Self::SandboxSourceCache => "sandbox.source_cache",
            Self::KubernetesContext => "sandbox.kubernetes.context",
            Self::KubernetesNamespace => "sandbox.kubernetes.namespace",
            Self::KubernetesPreparedImages => "sandbox.kubernetes.prepared_images",
            Self::KubernetesImagePullSecrets => "sandbox.kubernetes.image_pull_secrets",
            Self::KubernetesHelper => "sandbox.kubernetes.helper",
            Self::KubernetesDindImage => "sandbox.kubernetes.dind_image",
            Self::KubernetesImagePublicationRepository => {
                "sandbox.kubernetes.image_publication.repository"
            }
            Self::KubernetesImagePublicationCredentials => {
                "sandbox.kubernetes.image_publication.credentials"
            }
            Self::AgentModelBinding => "agent.model_binding",
            Self::AgentVersion => "agent.version",
            Self::ProfileIds => "endpoint_profiles (authored ids)",
        }
    }
}

/// One explicitly declared private input of this invocation.
///
/// A reference names a **field**, never a value: the value travels only
/// through the invocation-scoped private handoff. The child adopts the
/// handoff, checks that it supplies exactly the declared references, and
/// refuses a missing, duplicate or mismatched binding rather than falling back
/// to masked text, another phase's value or an ambient variable.
///
/// The vocabulary is a closed inventory of the authored material that is not
/// proven secret-free — not a sensitive-key heuristic. A URL can carry
/// userinfo, a repository mapping's **keys** are URLs, and arbitrary argv is a
/// concrete credential channel, so each whole field travels privately and
/// execution is reconstructed from the exact authored value.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EvalRunPrivateInputRefV2 {
    /// One phase-scoped environment value, by variable name.
    Environment {
        /// The phase the value belongs to.
        phase: EvalRunPrivatePhaseV2,
        /// The environment variable name.
        name: String,
        /// The opaque token of the run-local endpoint profile the value is
        /// bound to.
        ///
        /// Required for [`EvalRunPrivatePhaseV2::Credential`] and refused for
        /// every other phase: two A/B profiles may legitimately name the same
        /// credential variable, and without the profile the two bindings would
        /// be indistinguishable and the request would be unencodable.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        endpoint_profile_id: Option<EvalRunTokenV2>,
    },
    /// One endpoint profile's arbitrary `extra` body fields.
    ///
    /// The authored `extra` is an open JSON object with no proven secret-free
    /// field contract, so it is never a request field; this reference declares
    /// that the profile has one and its whole value travels out-of-band,
    /// preserving absent versus empty object.
    EndpointExtra {
        /// The run-local endpoint profile id.
        endpoint_profile_id: EvalRunTokenV2,
    },
    /// One endpoint profile's entire ordered URL list.
    ///
    /// A URL can carry userinfo and query or fragment text, so the whole list
    /// travels out-of-band and is restored exactly, in order, before the
    /// existing URL validation and auth lowering run.
    ProfileUrls {
        /// The opaque token of the run-local endpoint profile.
        endpoint_profile_id: EvalRunTokenV2,
    },
    /// A `dataset.kind: git` task package's whole repository string.
    ///
    /// Whether a URL or a local path, it travels out-of-band so no
    /// username/password splitting or URI reserialization happens at this seam.
    GitRepository,
    /// A Harbor dataset's whole repository mapping.
    ///
    /// Its **keys** can be credential-bearing URLs, so the entire mapping
    /// travels out-of-band rather than putting a private URL in its own
    /// reference; exact keys, paths and key order are preserved.
    DatasetRepositories,
    /// An inline instruction task's entire authored prose.
    ///
    /// Prose is arbitrary text: it can carry a credential-bearing URL or any
    /// other literal, so it is not proven secret-free and travels whole.
    DatasetInstruction,
    /// One endpoint profile's effective wire model id.
    ///
    /// Arbitrary authored text, not a closed vocabulary, so it travels whole.
    ProfileModel {
        /// The opaque token of the run-local endpoint profile.
        endpoint_profile_id: EvalRunTokenV2,
    },
    /// One endpoint profile's explicit provider request path.
    ///
    /// Authored validation permits any absolute URL path without query or
    /// fragment, and a path can carry a credential, so it travels whole.
    ProfilePath {
        /// The opaque token of the run-local endpoint profile.
        endpoint_profile_id: EvalRunTokenV2,
    },
    /// The task sandbox's explicit Docker image override.
    ///
    /// An arbitrary image reference, so it travels whole.
    SandboxImage,
    /// An external agent's entire optional argv vector.
    ///
    /// Not only detected secret arguments: argument boundaries, order and bytes
    /// are preserved, and the vector is never concatenated into a shell command
    /// or copied into engine launch argv.
    AgentCommand,
    /// One whole authored field named exactly by [`EvalRunPrivateFieldV2`].
    Field {
        /// The authored field this reference binds.
        field: EvalRunPrivateFieldV2,
    },
    /// The original authored input, retained for private archival semantics.
    ///
    /// Retained-input provenance and the original locks, phase overrides and
    /// preparation posture stay private handoff material, never protocol
    /// fields; the reference carries only the digest that binds the handoff to
    /// this invocation.
    AuthoredDocument {
        /// Lowercase hex SHA-256 of the original authored bytes.
        sha256: String,
    },
}

/// The resolved `--ui` surface requirement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunPresentationV2 {
    /// The resolved UI mode.
    pub ui: EvalRunUiV2,
    /// The operator chose it (`--ui` or `-q`) rather than taking the default.
    pub is_explicit: bool,
}

/// The closed `--ui` vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunUiV2 {
    /// A full-screen suite dashboard on a TTY, falling back to simple.
    Dashboard,
    /// Progress lines.
    Simple,
    /// The final summary only.
    None,
}

/// The closed resolved-route response vocabulary.
///
/// The child resolves exactly one of these from acquired metadata and expanded
/// membership, after acquisition and before planning, and reports it in
/// [`EvalRunPlannedV2`]. It is never a fallback selector: an unknown tag is
/// refused and no variant stands in for another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunRouteV2 {
    /// A journaled eval run on the scheduler.
    Scheduled,
    /// One ordinary trial on the single-worker driver.
    SingleTrial,
    /// A retained package-terminal route: early re-emission, or a new verifier
    /// pass over retained evidence.
    RetainedTerminal,
}

impl EvalRunRouteV2 {
    /// Every route, in vocabulary order.
    pub const ALL: [Self; 3] = [Self::Scheduled, Self::SingleTrial, Self::RetainedTerminal];

    /// The exact wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scheduled => "scheduled",
            Self::SingleTrial => "single_trial",
            Self::RetainedTerminal => "retained_terminal",
        }
    }

    /// Resolve a wire spelling, or `None` for an unknown route.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|route| route.as_str() == value)
    }
}

/// The closed session-frame `event` vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunSessionKindV2 {
    /// The child's first frame: the session exists, with invocation identity
    /// only.
    SessionStarted,
    /// One observed preparation phase entry.
    PreparationPhase,
    /// One observed preparation counter revision.
    PreparationProgress,
    /// The child's session admission frame.
    Planned,
    /// The parent's one-line acknowledgement or refusal.
    Admitted,
    /// The parent's refusal of an admitted plan.
    Refused,
}

impl EvalRunSessionKindV2 {
    /// Every session kind, in vocabulary order.
    pub const ALL: [Self; 6] = [
        Self::SessionStarted,
        Self::PreparationPhase,
        Self::PreparationProgress,
        Self::Planned,
        Self::Admitted,
        Self::Refused,
    ];

    /// The exact wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SessionStarted => "session_started",
            Self::PreparationPhase => "preparation_phase",
            Self::PreparationProgress => "preparation_progress",
            Self::Planned => "planned",
            Self::Admitted => "admitted",
            Self::Refused => "refused",
        }
    }

    /// Resolve a wire spelling, or `None` for an unknown kind.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.as_str() == value)
    }
}

/// The closed preparation-phase vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunPreparationPhaseKindV2 {
    /// Resolving the authored document or shortcut selection.
    Resolve,
    /// Acquiring the selected sources.
    Sources,
    /// Preflighting the resolved endpoints.
    Preflight,
    /// Preparing or reusing the task images.
    Images,
    /// Evaluating task eligibility.
    Eligibility,
}

impl EvalRunPreparationPhaseKindV2 {
    /// Every phase, in the order the child observes them.
    pub const ALL: [Self; 5] = [
        Self::Resolve,
        Self::Sources,
        Self::Preflight,
        Self::Images,
        Self::Eligibility,
    ];

    /// The exact wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Resolve => "resolve",
            Self::Sources => "sources",
            Self::Preflight => "preflight",
            Self::Images => "images",
            Self::Eligibility => "eligibility",
        }
    }

    /// Resolve a wire spelling, or `None` for an unknown phase.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|phase| phase.as_str() == value)
    }
}

/// The closed counter payload one preparation progress frame carries.
///
/// Only the phases with an existing counter contract report counters; every
/// other phase emits its entry frame alone rather than a fabricated zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case", deny_unknown_fields)]
pub enum EvalRunPreparationCountersV2 {
    /// Source acquisition: cumulative completed units and an optional total.
    Sources {
        /// Cumulative completed source units.
        completed: u64,
        /// The known total, absent while unknown.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total: Option<u64>,
    },
    /// Image preparation: cumulative prepared, reused and failed images.
    Images {
        /// Cumulative images prepared.
        prepared: u64,
        /// Cumulative images reused.
        reused: u64,
        /// Cumulative images that failed.
        failed: u64,
        /// The known total, absent while unknown.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total: Option<u64>,
    },
}

impl EvalRunPreparationCountersV2 {
    /// The phase this counter payload belongs to.
    #[must_use]
    pub const fn phase(self) -> EvalRunPreparationPhaseKindV2 {
        match self {
            Self::Sources { .. } => EvalRunPreparationPhaseKindV2::Sources,
            Self::Images { .. } => EvalRunPreparationPhaseKindV2::Images,
        }
    }

    /// The checked completion count this payload reports.
    ///
    /// Image completion is the sum of prepared, reused and failed; a source
    /// completion is its own cumulative count.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError::PreparationCounterOverflow`] when the image sum
    /// does not fit the counter domain.
    pub fn completion(self) -> Result<u64, EvalRunSessionError> {
        match self {
            Self::Sources { completed, .. } => Ok(completed),
            Self::Images {
                prepared,
                reused,
                failed,
                ..
            } => prepared
                .checked_add(reused)
                .and_then(|sum| sum.checked_add(failed))
                .ok_or(EvalRunSessionError::PreparationCounterOverflow),
        }
    }

    /// The optional total this payload reports.
    #[must_use]
    pub const fn total(self) -> Option<u64> {
        match self {
            Self::Sources { total, .. } | Self::Images { total, .. } => total,
        }
    }

    /// Validate this payload's own rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError`] naming the violated rule.
    pub fn validate(self) -> Result<(), EvalRunSessionError> {
        let completion = self.completion()?;
        // A known total cannot be smaller than what is already complete: the
        // counters are cumulative, so a smaller total would report negative
        // remaining work.
        if let Some(total) = self.total()
            && total < completion
        {
            return Err(EvalRunSessionError::PreparationTotalBelowCompletion { total, completion });
        }
        Ok(())
    }
}

/// Whether the admitted root was freshly created or retained from a prior run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunRootDispositionV2 {
    /// The child published a fresh root for this invocation.
    Fresh,
    /// The child retained an existing root for resume, regrade or a named job.
    Retained,
}

impl EvalRunRootDispositionV2 {
    /// Every disposition, in vocabulary order.
    pub const ALL: [Self; 2] = [Self::Fresh, Self::Retained];

    /// The exact wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::Retained => "retained",
        }
    }

    /// Resolve a wire spelling, or `None` for an unknown disposition.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|item| item.as_str() == value)
    }
}

/// The handle-derived identity of one admitted root.
///
/// Both arms are closed and carry the platform's own stable file identity, so
/// the fence is expressible on every supported target rather than being a
/// Unix-only design behind a portable name. A path, a path-derived hash, a plan
/// digest or a nonce file is not an identity: each of those names the successor
/// just as well as the original.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EvalRunRootIdentityV2 {
    /// The `st_dev`/`st_ino` pair of the held directory descriptor.
    Unix {
        /// The filesystem device number.
        device: u64,
        /// The inode number within that device.
        inode: u64,
    },
    /// The volume serial and file index of the held directory handle.
    Windows {
        /// The volume serial number.
        volume_serial: u64,
        /// The 128-bit file index as 32 lowercase hex digits.
        file_id: String,
    },
}

impl EvalRunRootIdentityV2 {
    /// The closed `kind` spelling.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Unix { .. } => "unix",
            Self::Windows { .. } => "windows",
        }
    }

    /// Validate this identity's bounds and rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError::InvalidRootIdentity`] when the identity is not a
    /// well-formed value of its own arm.
    pub fn validate(&self) -> Result<(), EvalRunSessionError> {
        match self {
            Self::Unix { .. } => Ok(()),
            Self::Windows { file_id, .. } => {
                // The Windows file index is a fixed-width 128-bit value; a
                // shorter or non-lowercase-hex spelling names a different
                // identity, so it is refused rather than normalized.
                if file_id.len() != 32
                    || !file_id
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                {
                    return Err(EvalRunSessionError::InvalidRootIdentity { kind: "windows" });
                }
                Ok(())
            }
        }
    }
}

/// The root-bound admission receipt.
///
/// This is the fence that makes admission mean "the parent holds *this* root",
/// not "the parent echoed the same session, ordinal, route and digest". The
/// enclosing frame supplies `session_id` and the frozen `plan_digest`; the
/// receipt binds them to a specific opened root rather than to a path-derived
/// token.
///
/// The values are metadata, not a capability: they never authorize a consumer
/// to open an independently supplied path, and a refusal may echo an offered
/// receipt for correlation without granting any authority.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunRootReceiptV2 {
    /// The opaque private reference to the admitted root.
    ///
    /// The same reference the request carried: the parent resolves it through
    /// its own invocation-local binding table, never by parsing a pathname out
    /// of it.
    pub run_dir_ref: EvalRunTokenV2,
    /// Whether this invocation published the root or retained it.
    pub disposition: EvalRunRootDispositionV2,
    /// The handle-derived identity of the root the child holds.
    pub identity: EvalRunRootIdentityV2,
}

impl EvalRunRootReceiptV2 {
    /// Validate this receipt's bounds and rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError`] naming the violated bound or rule.
    pub fn validate(&self) -> Result<(), EvalRunSessionError> {
        validate_path("root receipt reference", self.run_dir_ref.as_str()).map_err(|_| {
            EvalRunSessionError::InvalidPath {
                what: "root receipt reference",
            }
        })?;
        self.identity.validate()
    }
}

/// The child's session admission frame.
///
/// This is a **session** frame, distinct from the journal-derived `suite_plan`
/// observation: it reports what the child resolved and what it will do, not
/// what the journal holds. It is emitted after acquisition, binding and
/// planning, and the child waits for a matching [`EvalRunAdmissionV2`] before
/// it executes anything.
///
/// A refusal instead returns the typed terminal as its first and final frame,
/// carrying the resolved route when one was established; a failure before
/// route resolution leaves the route absent rather than guessing one, and no
/// plan digest or acknowledgement is invented for a refused request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunPlannedV2 {
    /// Always [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`].
    pub protocol_version: u32,
    /// Always [`EvalRunSessionKindV2::Planned`].
    pub event: EvalRunSessionKindV2,
    /// The invocation identity this session echoes from its request.
    pub session_id: String,
    /// This frame's ordinal in the child-to-parent session stream; preparation
    /// frames precede it and the terminal is the last. It is distinct from
    /// `EvalRunEventV2`'s observation sequence and from any journal position,
    /// and the two counters are never comparable.
    pub session_ordinal: u64,
    /// The route the child resolved from acquired metadata.
    pub route: EvalRunRouteV2,
    /// The digest of the run's `plan.json`, when the resolved route has written
    /// one before execution is admitted; absent when the route's plan document
    /// is published later. Never invented.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_digest: Option<String>,
    /// The exact opaque identity the child's admitted `EvalRunEventV2` stream
    /// will use, when the resolved route has eval run observation.
    ///
    /// A route without eval run observation advertises that absence rather than
    /// fabricating a suite identity. It is separate from `session_id` and from
    /// filesystem custody.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_run_id: Option<String>,
    /// The minimal disclosure-reviewed presenter metadata the parent needs to
    /// initialize its view. The parent must not guess these.
    pub presenter: EvalRunPresenterMetadataV2,
    /// What this run's observation surface can truthfully show, derived from
    /// the resolved configuration. The parent must not guess these.
    pub capabilities: EvalRunCapabilityMapV2,
    /// The root-bound admission receipt the parent must independently match.
    ///
    /// Required: an executable plan always names the root it holds, and an
    /// acknowledgement that cannot be compared against one authorizes nothing.
    pub root_receipt: EvalRunRootReceiptV2,
}

/// The child's first session frame.
///
/// It establishes that a session exists, with invocation identity only: it
/// names no route, plan, root or journal, and it is not a promise that any of
/// those will be created. Print-config synthesis retains its no-progress
/// completion path and emits no preparation frames.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunSessionStartedV2 {
    /// Always [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`].
    pub protocol_version: u32,
    /// Always [`EvalRunSessionKindV2::SessionStarted`].
    pub event: EvalRunSessionKindV2,
    /// The invocation identity this session echoes from its request.
    pub session_id: String,
    /// Always `0`: this is the first frame of the session stream.
    pub session_ordinal: u64,
    /// The admitted operation, echoed from the request.
    pub operation: EvalRunOperationV2,
}

/// One observed preparation phase entry.
///
/// It reports entry only: not completion, not trial membership, and not a
/// fabricated counter for a phase that has no counter contract.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunPreparationPhaseV2 {
    /// Always [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`].
    pub protocol_version: u32,
    /// Always [`EvalRunSessionKindV2::PreparationPhase`].
    pub event: EvalRunSessionKindV2,
    /// The invocation identity this session echoes from its request.
    pub session_id: String,
    /// This frame's ordinal in the child-to-parent session stream.
    pub session_ordinal: u64,
    /// The phase whose entry is reported.
    pub phase: EvalRunPreparationPhaseKindV2,
    /// A strictly increasing per-session revision naming this phase occurrence.
    ///
    /// A repeated phase gets a new revision, so a later occurrence's counters
    /// cannot look like a regression of the earlier one's.
    pub phase_revision: u64,
}

/// One observed preparation counter revision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunPreparationProgressV2 {
    /// Always [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`].
    pub protocol_version: u32,
    /// Always [`EvalRunSessionKindV2::PreparationProgress`].
    pub event: EvalRunSessionKindV2,
    /// The invocation identity this session echoes from its request.
    pub session_id: String,
    /// This frame's ordinal in the child-to-parent session stream.
    pub session_ordinal: u64,
    /// The phase occurrence these counters belong to.
    pub phase: EvalRunPreparationPhaseKindV2,
    /// The phase occurrence revision this progress reports within.
    pub phase_revision: u64,
    /// A revision increasing within that phase occurrence.
    pub revision: u64,
    /// The closed counter payload.
    pub counters: EvalRunPreparationCountersV2,
}

/// The disclosure-reviewed presenter metadata one admitted plan supplies.
///
/// This is the surface identity a view needs — the same identity the
/// journal-derived `suite_plan` observation carries — and never raw execution
/// configuration, endpoint URLs or any private value.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunPresenterMetadataV2 {
    /// Endpoint profile labels, in plan order. Every trial's
    /// `endpoint_profile_id` must appear here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profiles: Vec<String>,
    /// The view's one-line identity, when the resolved configuration has one.
    ///
    /// **Unproven, and therefore refused rather than carried.** A populated
    /// subtitle is an authored free-text literal with no disclosure proof, so
    /// it is refused. Omission is the
    /// required fail-closed behavior: the parent renders a generic local label
    /// of its own rather than echoing authoring.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<String>,
}

/// The parent's one-line acknowledgement of a [`EvalRunPlannedV2`].
///
/// The parent must acknowledge or refuse on every admitted path, including
/// shutdown. A malformed, duplicate, mismatched or missing acknowledgement
/// never authorizes execution, and only
/// [`EvalRunAdmissionV2::authorizes`] admits suite or trial execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case", deny_unknown_fields)]
pub enum EvalRunAdmissionV2 {
    /// The plan is admitted; the child may execute.
    Admitted {
        /// Always [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`].
        protocol_version: u32,
        /// The invocation identity this acknowledgement is bound to.
        session_id: String,
        /// This frame's own ordinal in the session stream.
        session_ordinal: u64,
        /// The `session_ordinal` of the exact planned frame being answered.
        ///
        /// An acknowledgement that does not echo the admitted frame's ordinal
        /// answers a different frame and never authorizes execution.
        planned_ordinal: u64,
        /// The route being acknowledged.
        route: EvalRunRouteV2,
        /// The acknowledged plan digest.
        ///
        /// Required: an admitted plan always has a frozen plan identity, and an
        /// acknowledgement that names none authorizes nothing.
        plan_digest: String,
        /// The acknowledged root receipt, echoed from the planned frame.
        ///
        /// Required, and compared in full by
        /// [`EvalRunAdmissionV2::authorizes`]: session, ordinal, route and
        /// digest matching alone cannot establish that the parent holds the
        /// same root the child does.
        root_receipt: EvalRunRootReceiptV2,
    },
    /// The plan is refused; the child disposes of prepared ownership through
    /// its existing cleanup authority and must not execute.
    Refused {
        /// Always [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`].
        protocol_version: u32,
        /// The invocation identity this refusal is bound to.
        session_id: String,
        /// This frame's own ordinal in the session stream.
        session_ordinal: u64,
        /// The `session_ordinal` of the exact planned frame being answered.
        planned_ordinal: u64,
        /// The route being refused.
        route: EvalRunRouteV2,
        /// The refused plan digest, when the planned frame carried one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        plan_digest: Option<String>,
        /// The offered receipt, echoed for correlation only.
        ///
        /// A refusal grants no authority whatever it echoes, and failure to
        /// obtain matching parent custody cannot become an admitted
        /// acknowledgement.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        root_receipt: Option<EvalRunRootReceiptV2>,
        /// A bounded, redaction-safe reason.
        reason: String,
    },
}

impl EvalRunAdmissionV2 {
    /// The frame's declared protocol version.
    #[must_use]
    pub const fn protocol_version(&self) -> u32 {
        match self {
            Self::Admitted {
                protocol_version, ..
            }
            | Self::Refused {
                protocol_version, ..
            } => *protocol_version,
        }
    }

    /// The invocation identity this frame is bound to.
    #[must_use]
    pub fn session_id(&self) -> &str {
        match self {
            Self::Admitted { session_id, .. } | Self::Refused { session_id, .. } => session_id,
        }
    }

    /// The route this frame names.
    #[must_use]
    pub const fn route(&self) -> EvalRunRouteV2 {
        match self {
            Self::Admitted { route, .. } | Self::Refused { route, .. } => *route,
        }
    }

    /// The plan digest this frame names.
    #[must_use]
    pub fn plan_digest(&self) -> Option<&str> {
        match self {
            Self::Admitted { plan_digest, .. } => Some(plan_digest),
            Self::Refused { plan_digest, .. } => plan_digest.as_deref(),
        }
    }

    /// The planned frame's ordinal this acknowledgement answers.
    #[must_use]
    pub const fn planned_ordinal(&self) -> u64 {
        match self {
            Self::Admitted {
                planned_ordinal, ..
            }
            | Self::Refused {
                planned_ordinal, ..
            } => *planned_ordinal,
        }
    }

    /// Whether this frame admits execution of `planned`.
    ///
    /// Only an `admitted` frame bound to the **exact planned frame** authorizes
    /// execution. Every part of the binding is checked: the invocation, the
    /// planned frame's own ordinal, the resolved route, the frozen plan
    /// identity, and the **complete root receipt**. A `refused` frame, another
    /// invocation's acknowledgement, an acknowledgement of a different planned
    /// frame, a route that differs from the resolved route, an admitted plan
    /// whose identity is absent, and any difference in the root reference,
    /// disposition or handle-derived identity all leave execution unauthorized.
    ///
    /// # Root custody
    ///
    /// The receipt is compared whole, not sampled: session, ordinal, route and
    /// digest matching cannot establish that the parent holds the same root the
    /// child does, so a receipt that agrees on the reference but not on the
    /// identity — the substitution this fence exists to catch — is a mismatch.
    /// Comparing the receipt is still only an equality check on values the
    /// parent must have obtained by independently opening the location from its
    /// own binding table under its own custody; this method cannot perform that
    /// acquisition and does not claim to.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError`] naming the mismatch.
    pub fn authorizes(&self, planned: &EvalRunPlannedV2) -> Result<(), EvalRunSessionError> {
        let Self::Admitted {
            session_id,
            planned_ordinal,
            route,
            plan_digest,
            root_receipt,
            ..
        } = self
        else {
            return Err(EvalRunSessionError::RefusedByParent);
        };
        if session_id != &planned.session_id {
            return Err(EvalRunSessionError::AdmissionSessionMismatch);
        }
        if *planned_ordinal != planned.session_ordinal {
            return Err(EvalRunSessionError::AdmissionOrdinalMismatch {
                planned: planned.session_ordinal,
                admitted: *planned_ordinal,
            });
        }
        if *route != planned.route {
            return Err(EvalRunSessionError::AdmissionRouteMismatch {
                planned: planned.route.as_str(),
                admitted: route.as_str(),
            });
        }
        // An admitted plan always has a frozen identity; an absent one cannot be
        // matched by an absent acknowledgement.
        let Some(planned_digest) = planned.plan_digest.as_deref() else {
            return Err(EvalRunSessionError::AdmissionPlanAbsent);
        };
        if plan_digest != planned_digest {
            return Err(EvalRunSessionError::AdmissionPlanMismatch);
        }
        // The complete receipt, field by field. An acknowledgement that names a
        // different root — or the same reference with a different identity — is
        // answering for a root the child does not hold.
        if root_receipt.run_dir_ref != planned.root_receipt.run_dir_ref {
            return Err(EvalRunSessionError::AdmissionRootReferenceMismatch);
        }
        if root_receipt.disposition != planned.root_receipt.disposition {
            return Err(EvalRunSessionError::AdmissionRootDispositionMismatch {
                planned: planned.root_receipt.disposition.as_str(),
                admitted: root_receipt.disposition.as_str(),
            });
        }
        if root_receipt.identity != planned.root_receipt.identity {
            return Err(EvalRunSessionError::AdmissionRootIdentityMismatch);
        }
        Ok(())
    }

    /// Whether this frame is a **correlated** refusal of `planned`.
    ///
    /// A refusal grants no authority whatever it echoes, so this is a
    /// classification rather than an authorization: a well-formed refusal that
    /// names the exact planned frame's session, ordinal, route and — when it
    /// echoes them — digest and root receipt is the parent's answer to *this*
    /// plan. A refusal that names another session, another planned frame,
    /// another route or another root is a mismatched reply, and a mismatched
    /// reply is a boundary fault rather than the engine's own refusal.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError::NotARefusal`] when the frame is an admitted
    /// acknowledgement, and the same mismatch errors [`Self::authorizes`]
    /// reports for a frame that answers a different plan.
    pub fn refuses(&self, planned: &EvalRunPlannedV2) -> Result<(), EvalRunSessionError> {
        let Self::Refused {
            session_id,
            planned_ordinal,
            route,
            plan_digest,
            root_receipt,
            ..
        } = self
        else {
            return Err(EvalRunSessionError::NotARefusal);
        };
        if session_id != &planned.session_id {
            return Err(EvalRunSessionError::AdmissionSessionMismatch);
        }
        if *planned_ordinal != planned.session_ordinal {
            return Err(EvalRunSessionError::AdmissionOrdinalMismatch {
                planned: planned.session_ordinal,
                admitted: *planned_ordinal,
            });
        }
        if *route != planned.route {
            return Err(EvalRunSessionError::AdmissionRouteMismatch {
                planned: planned.route.as_str(),
                admitted: route.as_str(),
            });
        }
        // A refusal's digest and receipt are optional echoes, so an absent one
        // is not a mismatch; a present one that disagrees is.
        if let (Some(refused), Some(planned_digest)) =
            (plan_digest.as_deref(), planned.plan_digest.as_deref())
            && refused != planned_digest
        {
            return Err(EvalRunSessionError::AdmissionPlanMismatch);
        }
        if let Some(receipt) = root_receipt {
            if receipt.run_dir_ref != planned.root_receipt.run_dir_ref {
                return Err(EvalRunSessionError::AdmissionRootReferenceMismatch);
            }
            if receipt.disposition != planned.root_receipt.disposition {
                return Err(EvalRunSessionError::AdmissionRootDispositionMismatch {
                    planned: planned.root_receipt.disposition.as_str(),
                    admitted: receipt.disposition.as_str(),
                });
            }
            if receipt.identity != planned.root_receipt.identity {
                return Err(EvalRunSessionError::AdmissionRootIdentityMismatch);
            }
        }
        Ok(())
    }
}

/// The run's advertised capabilities, in stable key order.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EvalRunCapabilityMapV2 {
    /// Status by capability; an absent entry reads as unavailable with
    /// [`EvalRunReasonCodeV2::NotConfigured`], never as available.
    pub capabilities: BTreeMap<EvalRunCapabilityV2, EvalRunCapabilityStatusV2>,
}

impl EvalRunCapabilityMapV2 {
    /// The advertised status of `capability`.
    #[must_use]
    pub fn get(&self, capability: EvalRunCapabilityV2) -> Option<&EvalRunCapabilityStatusV2> {
        self.capabilities.get(&capability)
    }
}

/// A fact class the observation surface may or may not provide for a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunCapabilityV2 {
    /// Durable lifecycle from the suite journal.
    CommittedLifecycle,
    /// Durable lifecycle on a journal-less route (the direct-terminal run):
    /// admission via the exclusively created trial directory, terminal and
    /// close via the validated closure — never the suite journal and never
    /// journal-repairable (a loss is a typed gap; the retained re-read is
    /// the recovery).
    ClosureLifecycle,
    /// Settled model calls, including issued failures.
    SettledModelCalls,
    /// Live model-start and tool execution spans.
    LiveModelToolSpans,
    /// Per-call token deltas as they stream.
    TokenDeltas,
    /// The finalized, authoritative report.
    FinalReport,
    /// The validated final trajectory evidence.
    FinalTrajectory,
    /// Established resource-release facts.
    ResourceRelease,
}

/// Whether the surface provides a capability for this run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum EvalRunCapabilityStatusV2 {
    /// Provided for this run.
    Available,
    /// Not yet provided; expected to become available.
    Pending {
        /// Why it is pending.
        reason: EvalRunTypedReasonV2,
    },
    /// This run cannot provide it (agent kind, deployment form).
    Unsupported {
        /// Why it is unsupported.
        reason: EvalRunTypedReasonV2,
    },
    /// Expected but currently not provided.
    Unavailable {
        /// Why it is unavailable.
        reason: EvalRunTypedReasonV2,
    },
}

/// A bounded machine-readable reason code for a non-available capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunReasonCodeV2 {
    /// The producing component is not wired to this observation surface.
    ProducerNotAttached,
    /// This agent kind does not produce the fact.
    AgentKindUnsupported,
    /// The fact is sensitive and requires the evidence permission.
    PermissionRequired,
    /// The run was not configured to produce the fact.
    NotConfigured,
    /// This deployment form does not offer the fact.
    DeploymentUnsupported,
    /// A reason not otherwise classified.
    Other,
}

/// A bounded typed reason.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunTypedReasonV2 {
    /// The machine-readable code.
    pub code: EvalRunReasonCodeV2,
    /// Bounded human-readable detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// A request that is not a well-formed, admissible `EvalRunRequestV2`.
#[derive(Debug, thiserror::Error)]
pub enum EvalRunRequestError {
    /// The request exceeds its byte bound; refused before parsing.
    #[error("eval run request is {actual} bytes, over the {limit}-byte bound")]
    Oversize {
        /// The enforced bound.
        limit: usize,
        /// The observed size.
        actual: usize,
    },
    /// The request is not a well-formed envelope or payload.
    #[error("malformed eval run request: {0}")]
    Malformed(#[from] serde_json::Error),
    /// The request declares a protocol version other than
    /// [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`].
    #[error("unsupported eval run request protocol version {found:?}")]
    UnsupportedVersion {
        /// The declared version.
        found: Option<u64>,
    },
    /// The request declares no `intent.operation`.
    #[error("eval run request lacks an intent operation")]
    MissingOperation,
    /// The request declares an unknown `intent.operation`.
    #[error("unknown eval run intent operation {operation:?}")]
    UnknownOperation {
        /// The declared operation.
        operation: String,
    },
    /// A path-like field is empty, oversized or holds control characters.
    #[error("eval run request {what} is empty, oversized, or contains control characters")]
    InvalidPath {
        /// The offending field.
        what: &'static str,
    },
    /// A name-like field is empty, oversized or holds control characters.
    #[error("eval run request {what} is empty, oversized, or contains control characters")]
    InvalidName {
        /// The offending field.
        what: &'static str,
    },
    /// A free-text field is oversized or holds control characters.
    #[error("eval run request {what} is oversized or contains control characters")]
    InvalidText {
        /// The offending field.
        what: &'static str,
    },
    /// A digest is not 64 lowercase hex characters.
    #[error("eval run request {what} is not a lowercase hex SHA-256")]
    InvalidDigest {
        /// The offending field.
        what: &'static str,
    },
    /// A numeric field is not finite, or is not positive where it must be.
    #[error("eval run request {what} is not a finite positive value")]
    InvalidNumber {
        /// The offending field.
        what: &'static str,
    },
    /// The request declares more private inputs than the handoff bound admits.
    #[error("eval run request declares {count} private inputs, over the {limit} bound")]
    TooManyPrivateInputs {
        /// The enforced bound.
        limit: usize,
        /// The declared count.
        count: usize,
    },
    /// The same private input is declared twice.
    #[error("eval run request declares private input {what:?} more than once")]
    DuplicatePrivateInput {
        /// The duplicated reference's canonical identity.
        what: String,
    },
    /// A private-input reference names a field the request does not have.
    #[error("eval run request declares an unresolved private input {what}")]
    UnresolvedPrivateInput {
        /// The offending reference.
        what: String,
    },
    /// An environment variable name has no private-input reference, so its
    /// value could only come from an ambient fallback.
    #[error("eval run request {what} {name:?} has no private-input binding")]
    MissingPrivateInput {
        /// The offending field.
        what: &'static str,
        /// The unbound variable name.
        name: String,
    },
    /// The request declares more endpoint profiles than the suite admits.
    #[error("eval run request declares {count} endpoint profiles, over the {limit} bound")]
    TooManyEndpointProfiles {
        /// The enforced bound.
        limit: usize,
        /// The declared count.
        count: usize,
    },
    /// An opaque token is empty, oversized or holds control characters.
    #[error("eval run request token is empty, oversized, or contains control characters")]
    InvalidToken,
    /// A credential binding names no endpoint profile.
    #[error("eval run request credential binding {name:?} names no endpoint profile")]
    CredentialWithoutProfile {
        /// The credential variable name.
        name: String,
    },
    /// A non-credential binding names an endpoint profile.
    #[error(
        "eval run request binding {name:?} names an endpoint profile outside the credential phase"
    )]
    ProfileOnNonCredential {
        /// The variable name.
        name: String,
    },
}

/// A session frame that is not a well-formed, admissible admission frame.
#[derive(Debug, thiserror::Error)]
pub enum EvalRunSessionError {
    /// The frame exceeds its byte bound; refused before parsing.
    #[error("eval run session frame is {actual} bytes, over the {limit}-byte bound")]
    Oversize {
        /// The enforced bound.
        limit: usize,
        /// The observed size.
        actual: usize,
    },
    /// The frame is not a well-formed envelope or payload.
    #[error("malformed eval run session frame: {0}")]
    Malformed(#[from] serde_json::Error),
    /// The frame declares a protocol version other than
    /// [`EVAL_RUN_REQUEST_PROTOCOL_VERSION`].
    #[error("unsupported eval run session protocol version {found:?}")]
    UnsupportedVersion {
        /// The declared version.
        found: Option<u64>,
    },
    /// The frame declares no `event` discriminator.
    #[error("eval run session frame lacks an event kind")]
    MissingKind,
    /// The frame declares an unknown `event` discriminator.
    #[error("unknown eval run session kind {kind:?}")]
    UnknownKind {
        /// The declared kind.
        kind: String,
    },
    /// A plan digest is not 64 lowercase hex characters.
    #[error("eval run session {what} is not a lowercase hex SHA-256")]
    InvalidDigest {
        /// The offending field.
        what: &'static str,
    },
    /// A free-text field is oversized or holds control characters.
    #[error("eval run session {what} is oversized or contains control characters")]
    InvalidText {
        /// The offending field.
        what: &'static str,
    },
    /// A path-like field is empty, oversized or holds control characters.
    #[error("eval run session {what} is empty, oversized, or contains control characters")]
    InvalidPath {
        /// The offending field.
        what: &'static str,
    },
    /// The parent refused the plan.
    #[error("the parent refused the admitted plan")]
    RefusedByParent,
    /// The frame is an admitted acknowledgement, not a refusal.
    #[error("the admission frame is an acknowledgement, not a refusal")]
    NotARefusal,
    /// The acknowledgement is bound to another invocation's session.
    #[error("admission is bound to a different session than the planned frame")]
    AdmissionSessionMismatch,
    /// The acknowledgement answers a different planned frame.
    #[error("admission answers planned ordinal {admitted}, but the frame is ordinal {planned}")]
    AdmissionOrdinalMismatch {
        /// The planned frame's ordinal.
        planned: u64,
        /// The ordinal the acknowledgement named.
        admitted: u64,
    },
    /// The admitted plan has no frozen identity, so nothing can authorize it.
    #[error("the admitted plan carries no plan identity; no acknowledgement can authorize it")]
    AdmissionPlanAbsent,
    /// A suite route names no observation identity.
    #[error("a scheduled route must name the observation run identity its event stream will use")]
    MissingEvalRunIdentity,
    /// A suite route names an observation identity its plan does not derive.
    #[error("the eval run id is not `run-{{plan_digest}}` for this plan")]
    EvalRunIdentityMismatch,
    /// A suite route names an observation identity without a plan to derive it.
    #[error("a eval run id requires the plan digest it is derived from")]
    EvalRunIdentityWithoutPlan,
    /// A route without eval run observation fabricated an observation identity.
    #[error("a route without eval run observation must not carry a eval run id")]
    FabricatedEvalRunIdentity,
    /// The acknowledgement names a different route than the planned frame.
    #[error("admission names route {admitted:?}, but the plan resolved {planned:?}")]
    AdmissionRouteMismatch {
        /// The planned route.
        planned: &'static str,
        /// The admitted route.
        admitted: &'static str,
    },
    /// The acknowledgement names a different plan identity than the planned
    /// frame.
    #[error("admission names a plan identity the planned frame did not resolve")]
    AdmissionPlanMismatch,
    /// A capability reason detail is empty.
    #[error("eval run session capability reason detail is empty")]
    EmptyReasonDetail,
    /// A root identity is not a well-formed value of its own arm.
    #[error("eval run session {kind} root identity is malformed")]
    InvalidRootIdentity {
        /// The identity kind.
        kind: &'static str,
    },
    /// The acknowledgement names a different root reference than the plan.
    #[error("admission names a root reference the planned frame did not admit")]
    AdmissionRootReferenceMismatch,
    /// The acknowledgement names a different root disposition than the plan.
    #[error("admission names root disposition {admitted:?}, but the plan admitted {planned:?}")]
    AdmissionRootDispositionMismatch {
        /// The planned disposition.
        planned: &'static str,
        /// The admitted disposition.
        admitted: &'static str,
    },
    /// The acknowledgement names a different handle-derived root identity.
    #[error("admission names a root identity the planned frame did not admit")]
    AdmissionRootIdentityMismatch,
    /// A session-started frame is not the first frame of its session.
    #[error("session_started must carry ordinal 0, not {ordinal}")]
    SessionStartedOrdinal {
        /// The ordinal the frame carried.
        ordinal: u64,
    },
    /// A preparation progress frame's counters belong to another phase.
    #[error("preparation progress reports {phase:?} counters for phase {reported:?}")]
    PreparationScopePhaseMismatch {
        /// The phase the frame reports.
        reported: &'static str,
        /// The phase the counters belong to.
        phase: &'static str,
    },
    /// A known preparation total is smaller than the completed work.
    #[error("preparation total {total} is smaller than the {completion} already complete")]
    PreparationTotalBelowCompletion {
        /// The reported total.
        total: u64,
        /// The reported completion.
        completion: u64,
    },
    /// The image completion sum does not fit the counter domain.
    #[error("preparation image counters overflow their domain")]
    PreparationCounterOverflow,
    /// A presenter subtitle was carried while its projection is unproven.
    #[error(
        "the presenter subtitle has no proven public projection; omit it and let the parent \
         render a generic local label"
    )]
    UnprovenPresenterSubtitle,
}

impl EvalRunRequestV2 {
    /// Validate this request's bounds, vocabulary and private-input bindings.
    ///
    /// Called by both [`Self::encode`] and [`decode_eval_run_request`], so a
    /// producer cannot emit a request a reader would refuse, and a foreign
    /// request is refused rather than partially interpreted.
    ///
    /// # Errors
    ///
    /// [`EvalRunRequestError`] naming the violated bound or rule.
    pub fn validate(&self) -> Result<(), EvalRunRequestError> {
        if self.protocol_version != EVAL_RUN_REQUEST_PROTOCOL_VERSION {
            return Err(EvalRunRequestError::UnsupportedVersion {
                found: Some(u64::from(self.protocol_version)),
            });
        }
        validate_name("session_id", &self.session_id)?;
        for reference in [self.run_dir_ref.as_ref(), self.base_ref.as_ref()]
            .into_iter()
            .flatten()
        {
            validate_path("private location reference", reference.as_str())?;
        }
        validate_private_inputs(self.intent.private_inputs())?;
        // A reference without its private binding, or a binding without its
        // reference, is a mismatched pair and fails closed.
        for (reference, field) in [
            (self.run_dir_ref.is_some(), EvalRunPrivateFieldV2::RunDir),
            (self.base_ref.is_some(), EvalRunPrivateFieldV2::Base),
        ] {
            if reference {
                require_field(field, self.intent.private_inputs())?;
            } else {
                refuse_field(field, self.intent.private_inputs())?;
            }
        }
        match &self.intent {
            EvalRunIntentV2::Run(intent) => {
                intent.execution.validate()?;
                let refs = intent.private_inputs.as_slice();
                bind_environment_names(
                    "task_environment",
                    &intent.task_environment,
                    EvalRunPrivatePhaseV2::Task,
                    refs,
                )?;
                bind_environment_names(
                    "agent.env",
                    &intent.execution.agent.env,
                    EvalRunPrivatePhaseV2::Agent,
                    refs,
                )?;
                bind_environment_names(
                    "verifier.env",
                    &intent.execution.verifier.env,
                    EvalRunPrivatePhaseV2::Verifier,
                    refs,
                )?;
                for (id, profile) in &intent.execution.endpoint_profiles {
                    bind_profile_credentials(id, profile, refs)?;
                    require_private_input(
                        "endpoint_profiles.model",
                        id.as_str(),
                        refs,
                        |reference| {
                            matches!(
                                reference,
                                EvalRunPrivateInputRefV2::ProfileModel {
                                    endpoint_profile_id
                                } if endpoint_profile_id == id
                            )
                        },
                    )?;
                    bind_profile_path(id, refs)?;
                    // A profile's ordered URLs always exist and always travel
                    // privately: a URL can carry userinfo.
                    require_private_input(
                        "endpoint_profiles.urls",
                        id.as_str(),
                        refs,
                        |reference| {
                            matches!(
                                reference,
                                EvalRunPrivateInputRefV2::ProfileUrls {
                                    endpoint_profile_id
                                } if endpoint_profile_id == id
                            )
                        },
                    )?;
                    bind_endpoint_extras(id, refs)?;
                }
                bind_sandbox_image(&intent.execution.sandbox, refs)?;
                bind_sandbox_fields(&intent.execution.sandbox, refs)?;
                bind_kubernetes_fields(&intent.execution.sandbox, refs)?;
                bind_agent_fields(&intent.execution.agent, refs)?;
                refuse_unknown_profile_references(&intent.execution.endpoint_profiles, refs)?;
                bind_dataset_private_fields(&intent.execution.dataset, refs)?;
                bind_agent_command(&intent.execution.agent, refs)?;
                // The authored profile ids are free-form text, so the wire keys
                // are opaque tokens and the ids travel privately. The binding
                // is what lets reconstruction put each profile back under the
                // id its author wrote, so it is required rather than optional.
                require_field(EvalRunPrivateFieldV2::ProfileIds, refs)?;
            }
            EvalRunIntentV2::Resume(intent) | EvalRunIntentV2::Regrade(intent) => {
                bind_environment_names(
                    "task_environment",
                    &intent.task_environment,
                    EvalRunPrivatePhaseV2::Task,
                    intent.private_inputs.as_slice(),
                )?;
            }
        }
        Ok(())
    }

    /// Serialize this request as one bounded `EvalRunRequestV2` frame.
    ///
    /// # Errors
    ///
    /// [`EvalRunRequestError`] when the request violates its bounds or rules,
    /// or the encoded frame exceeds [`MAX_EVAL_RUN_REQUEST_BYTES`].
    pub fn encode(&self) -> Result<String, EvalRunRequestError> {
        self.validate()?;
        let encoded = serde_json::to_string(self)?;
        // The bound counts the single framing LF the writer appends, exactly as
        // the bounded reader does.
        if encoded.len() + 1 > MAX_EVAL_RUN_REQUEST_BYTES {
            return Err(EvalRunRequestError::Oversize {
                limit: MAX_EVAL_RUN_REQUEST_BYTES,
                actual: encoded.len() + 1,
            });
        }
        Ok(encoded)
    }
}

impl EvalRunExecutionFieldsV2 {
    /// Validate the lowered execution fields' bounds and numeric rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunRequestError`] naming the violated bound or rule.
    pub fn validate(&self) -> Result<(), EvalRunRequestError> {
        if self.endpoint_profiles.len() > MAX_EVAL_RUN_ENDPOINT_PROFILES {
            return Err(EvalRunRequestError::TooManyEndpointProfiles {
                limit: MAX_EVAL_RUN_ENDPOINT_PROFILES,
                count: self.endpoint_profiles.len(),
            });
        }
        self.dataset.validate()?;
        for (token, profile) in &self.endpoint_profiles {
            validate_path("endpoint profile token", token.as_str())?;
            if let Some(name) = &profile.api_key_env {
                validate_name("endpoint profile api_key_env", name)?;
            }
            if let Some(name) = &profile.bearer_token_env {
                validate_name("endpoint profile bearer_token_env", name)?;
            }
            for (header, name) in &profile.headers_env {
                validate_name("endpoint profile header name", header)?;
                validate_name("endpoint profile headers_env", name)?;
            }
        }
        self.agent.validate()?;
        if let Some(run) = &self.run {
            run.validate()?;
        }
        Ok(())
    }
}

impl EvalRunDatasetV2 {
    /// Validate this dataset selection's bounds.
    ///
    /// # Errors
    ///
    /// [`EvalRunRequestError`] naming the violated bound.
    pub fn validate(&self) -> Result<(), EvalRunRequestError> {
        // Every non-enum leaf of a dataset selection travels privately, so
        // there is nothing here beyond the token bounds.
        match self {
            Self::Local | Self::Git | Self::Instruction => Ok(()),
            Self::Openlab { tasks } | Self::Harbor { tasks, .. } => {
                for task in tasks {
                    validate_path("dataset.tasks token", task.as_str())?;
                }
                Ok(())
            }
        }
    }
}

impl EvalRunAgentV2 {
    /// Validate the agent selection's bounds and numeric rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunRequestError`] naming the violated bound or rule.
    pub fn validate(&self) -> Result<(), EvalRunRequestError> {
        for name in &self.env {
            validate_name("agent.env", name)?;
        }
        for (what, value) in [
            (
                "agent.limits.wall_time_seconds",
                self.limits.wall_time_seconds,
            ),
            (
                "agent.limits.command_timeout_seconds",
                self.limits.command_timeout_seconds,
            ),
        ] {
            if value.is_some_and(|value| !value.is_finite()) {
                return Err(EvalRunRequestError::InvalidNumber { what });
            }
        }
        if let Some(sampling) = &self.sampling
            && sampling.temperature.is_some_and(|value| !value.is_finite())
        {
            return Err(EvalRunRequestError::InvalidNumber {
                what: "agent.sampling.temperature",
            });
        }
        if let Some(delegation) = &self.delegation
            && [
                delegation.max_depth,
                delegation.max_live,
                delegation.max_total,
                delegation.child_model_calls,
            ]
            .contains(&0)
        {
            return Err(EvalRunRequestError::InvalidNumber {
                what: "agent.delegation",
            });
        }
        Ok(())
    }
}

impl EvalRunRunSectionV2 {
    /// Validate the suite section's numeric rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunRequestError`] naming the violated rule.
    pub fn validate(&self) -> Result<(), EvalRunRequestError> {
        if self.repetitions == 0 {
            return Err(EvalRunRequestError::InvalidNumber {
                what: "run.repetitions",
            });
        }
        if self.retry.max_trials == 0 {
            return Err(EvalRunRequestError::InvalidNumber {
                what: "run.retry.max_trials",
            });
        }
        if self.concurrency.docker_ops == 0 {
            return Err(EvalRunRequestError::InvalidNumber {
                what: "run.concurrency.docker_ops",
            });
        }
        for size in [self.concurrency.trials, self.concurrency.verifiers] {
            if matches!(size, EvalRunPoolSizeV2::Fixed(0)) {
                return Err(EvalRunRequestError::InvalidNumber {
                    what: "run.concurrency",
                });
            }
        }
        if let Some(timeouts) = &self.timeout_multipliers
            && !all_finite(&[
                timeouts.general,
                timeouts.agent,
                timeouts.verifier,
                timeouts.agent_setup,
                timeouts.environment_build,
            ])
        {
            return Err(EvalRunRequestError::InvalidNumber {
                what: "run.timeout_multipliers",
            });
        }
        if let Some(budgets) = &self.budgets
            && !all_finite(&[
                budgets.admission_wait_seconds,
                budgets.agent_provision_seconds,
                budgets.verifier_provision_seconds,
            ])
        {
            return Err(EvalRunRequestError::InvalidNumber {
                what: "run.budgets",
            });
        }
        Ok(())
    }
}

/// The envelope rules every child-to-parent session frame obeys.
fn validate_session_envelope(
    protocol_version: u32,
    event: EvalRunSessionKindV2,
    expected: EvalRunSessionKindV2,
    session_id: &str,
) -> Result<(), EvalRunSessionError> {
    if protocol_version != EVAL_RUN_REQUEST_PROTOCOL_VERSION {
        return Err(EvalRunSessionError::UnsupportedVersion {
            found: Some(u64::from(protocol_version)),
        });
    }
    if event != expected {
        return Err(EvalRunSessionError::UnknownKind {
            kind: event.as_str().to_owned(),
        });
    }
    validate_session_name("session id", session_id)
}

impl EvalRunSessionStartedV2 {
    /// Validate this frame's bounds and rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError`] naming the violated bound or rule.
    pub fn validate(&self) -> Result<(), EvalRunSessionError> {
        validate_session_envelope(
            self.protocol_version,
            self.event,
            EvalRunSessionKindV2::SessionStarted,
            &self.session_id,
        )?;
        // The session's own first frame: a later ordinal would claim frames
        // that were never emitted.
        if self.session_ordinal != 0 {
            return Err(EvalRunSessionError::SessionStartedOrdinal {
                ordinal: self.session_ordinal,
            });
        }
        Ok(())
    }

    /// Serialize this frame as one bounded session frame.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError`] when the frame violates its rules or exceeds the
    /// session frame bound.
    pub fn encode(&self) -> Result<String, EvalRunSessionError> {
        self.validate()?;
        encode_session_frame(self)
    }
}

impl EvalRunPreparationPhaseV2 {
    /// Validate this frame's bounds and rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError`] naming the violated bound or rule.
    pub fn validate(&self) -> Result<(), EvalRunSessionError> {
        validate_session_envelope(
            self.protocol_version,
            self.event,
            EvalRunSessionKindV2::PreparationPhase,
            &self.session_id,
        )
    }

    /// Serialize this frame as one bounded session frame.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError`] when the frame violates its rules or exceeds the
    /// session frame bound.
    pub fn encode(&self) -> Result<String, EvalRunSessionError> {
        self.validate()?;
        encode_session_frame(self)
    }
}

impl EvalRunPreparationProgressV2 {
    /// Validate this frame's bounds and rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError`] naming the violated bound or rule.
    pub fn validate(&self) -> Result<(), EvalRunSessionError> {
        validate_session_envelope(
            self.protocol_version,
            self.event,
            EvalRunSessionKindV2::PreparationProgress,
            &self.session_id,
        )?;
        // Counters are scoped to the phase that owns them: a progress frame
        // reporting source counters for the image phase would describe work
        // that phase never performed.
        if self.counters.phase() != self.phase {
            return Err(EvalRunSessionError::PreparationScopePhaseMismatch {
                reported: self.phase.as_str(),
                phase: self.counters.phase().as_str(),
            });
        }
        self.counters.validate()
    }

    /// Serialize this frame as one bounded session frame.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError`] when the frame violates its rules or exceeds the
    /// session frame bound.
    pub fn encode(&self) -> Result<String, EvalRunSessionError> {
        self.validate()?;
        encode_session_frame(self)
    }
}

impl EvalRunPlannedV2 {
    /// Validate this admission frame's bounds and rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError`] naming the violated bound or rule.
    pub fn validate(&self) -> Result<(), EvalRunSessionError> {
        if self.protocol_version != EVAL_RUN_REQUEST_PROTOCOL_VERSION {
            return Err(EvalRunSessionError::UnsupportedVersion {
                found: Some(u64::from(self.protocol_version)),
            });
        }
        if self.event != EvalRunSessionKindV2::Planned {
            return Err(EvalRunSessionError::UnknownKind {
                kind: "planned".to_owned(),
            });
        }
        if let Some(digest) = &self.plan_digest {
            validate_sha256("plan digest", digest).map_err(|_| {
                EvalRunSessionError::InvalidDigest {
                    what: "plan digest",
                }
            })?;
        }
        validate_session_name("session id", &self.session_id)?;
        // The observation identity is honest about absence: a route with suite
        // observation must name the exact identity its `EvalRunEventV2` stream
        // will use, and a route without one must not fabricate an identity.
        match (self.route, self.eval_run_id.as_deref()) {
            (EvalRunRouteV2::Scheduled, Some(eval_run_id)) => {
                validate_session_name("eval run id", eval_run_id)?;
                let Some(digest) = self.plan_digest.as_deref() else {
                    return Err(EvalRunSessionError::EvalRunIdentityWithoutPlan);
                };
                let expected = format!("run-{digest}");
                if eval_run_id != expected {
                    return Err(EvalRunSessionError::EvalRunIdentityMismatch);
                }
            }
            (EvalRunRouteV2::Scheduled, None) => {
                return Err(EvalRunSessionError::MissingEvalRunIdentity);
            }
            (EvalRunRouteV2::SingleTrial | EvalRunRouteV2::RetainedTerminal, Some(_)) => {
                return Err(EvalRunSessionError::FabricatedEvalRunIdentity);
            }
            (EvalRunRouteV2::SingleTrial | EvalRunRouteV2::RetainedTerminal, None) => {}
        }
        for profile in &self.presenter.profiles {
            validate_session_name("presenter profile label", profile)?;
        }
        if let Some(subtitle) = &self.presenter.subtitle {
            // Bounded and control-free is not a disclosure proof. Until the
            // separate public projection contract for presentation labels
            // lands, the only admitted value is absence.
            if subtitle.chars().count() > MAX_EVAL_RUN_TEXT_CHARS
                || subtitle.chars().any(char::is_control)
            {
                return Err(EvalRunSessionError::InvalidText {
                    what: "presenter subtitle",
                });
            }
            return Err(EvalRunSessionError::UnprovenPresenterSubtitle);
        }
        self.root_receipt.validate()?;
        validate_capabilities(&self.capabilities)
    }

    /// Serialize this frame as one bounded `planned` session frame.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError`] when the frame violates its rules or exceeds
    /// [`MAX_EVAL_RUN_EVENT_FRAME_BYTES`](crate::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES).
    pub fn encode(&self) -> Result<String, EvalRunSessionError> {
        self.validate()?;
        encode_session_frame(self)
    }
}

impl EvalRunAdmissionV2 {
    /// Validate this acknowledgement's bounds and rules.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError`] naming the violated bound or rule.
    pub fn validate(&self) -> Result<(), EvalRunSessionError> {
        if self.protocol_version() != EVAL_RUN_REQUEST_PROTOCOL_VERSION {
            return Err(EvalRunSessionError::UnsupportedVersion {
                found: Some(u64::from(self.protocol_version())),
            });
        }
        if let Some(digest) = self.plan_digest() {
            validate_sha256("plan digest", digest).map_err(|_| {
                EvalRunSessionError::InvalidDigest {
                    what: "plan digest",
                }
            })?;
        }
        validate_session_name("session id", self.session_id())?;
        match self {
            Self::Admitted { root_receipt, .. } => root_receipt.validate()?,
            Self::Refused {
                reason,
                root_receipt,
                ..
            } => {
                validate_text("refusal reason", reason).map_err(|_| {
                    EvalRunSessionError::InvalidText {
                        what: "refusal reason",
                    }
                })?;
                // An echoed receipt is correlation data, so it is validated for
                // well-formedness like any other value on this wire; it grants
                // nothing either way.
                if let Some(receipt) = root_receipt {
                    receipt.validate()?;
                }
            }
        }
        Ok(())
    }

    /// Serialize this acknowledgement as one bounded session frame.
    ///
    /// # Errors
    ///
    /// [`EvalRunSessionError`] when the frame violates its rules or exceeds
    /// [`MAX_EVAL_RUN_EVENT_FRAME_BYTES`](crate::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES).
    pub fn encode(&self) -> Result<String, EvalRunSessionError> {
        self.validate()?;
        encode_session_frame(self)
    }
}

/// Encode one session frame under the shared observation frame bound.
fn encode_session_frame<T: Serialize>(frame: &T) -> Result<String, EvalRunSessionError> {
    let encoded = serde_json::to_string(frame)?;
    // The bound counts the single framing LF the writer appends, exactly as the
    // bounded reader does.
    let limit = crate::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES;
    if encoded.len() + 1 > limit {
        return Err(EvalRunSessionError::Oversize {
            limit,
            actual: encoded.len() + 1,
        });
    }
    Ok(encoded)
}

/// Bounded, fail-closed decode of one `EvalRunRequestV2` frame.
///
/// The byte bound is checked before parsing, the protocol version and the
/// intent operation before the payload, and the request's own bounds and
/// private-input bindings after it.
///
/// # Errors
///
/// [`EvalRunRequestError`] naming the violated bound or rule.
pub fn decode_eval_run_request(frame: &[u8]) -> Result<EvalRunRequestV2, EvalRunRequestError> {
    if frame.len() > MAX_EVAL_RUN_REQUEST_BYTES {
        return Err(EvalRunRequestError::Oversize {
            limit: MAX_EVAL_RUN_REQUEST_BYTES,
            actual: frame.len(),
        });
    }
    let envelope: EvalRunRequestEnvelope = serde_json::from_slice(frame)?;
    if envelope.protocol_version != Some(u64::from(EVAL_RUN_REQUEST_PROTOCOL_VERSION)) {
        return Err(EvalRunRequestError::UnsupportedVersion {
            found: envelope.protocol_version,
        });
    }
    let operation = envelope
        .intent
        .and_then(|intent| intent.operation)
        .ok_or(EvalRunRequestError::MissingOperation)?;
    if EvalRunOperationV2::parse(&operation).is_none() {
        return Err(EvalRunRequestError::UnknownOperation { operation });
    }
    let request: EvalRunRequestV2 = serde_json::from_slice(frame)?;
    request.validate()?;
    Ok(request)
}

/// Bounded, fail-closed decode of one `planned` session frame.
///
/// # Errors
///
/// [`EvalRunSessionError`] naming the violated bound or rule.
pub fn decode_eval_run_planned(frame: &[u8]) -> Result<EvalRunPlannedV2, EvalRunSessionError> {
    let planned: EvalRunPlannedV2 =
        decode_session_frame(frame, EvalRunSessionKindV2::Planned, |frame| {
            serde_json::from_slice(frame).map_err(EvalRunSessionError::Malformed)
        })?;
    planned.validate()?;
    Ok(planned)
}

/// Bounded, fail-closed decode of one parent acknowledgement frame.
///
/// # Errors
///
/// [`EvalRunSessionError`] naming the violated bound or rule.
pub fn decode_eval_run_admission(frame: &[u8]) -> Result<EvalRunAdmissionV2, EvalRunSessionError> {
    let admission: EvalRunAdmissionV2 =
        decode_session_frame(frame, EvalRunSessionKindV2::Admitted, |frame| {
            serde_json::from_slice(frame).map_err(EvalRunSessionError::Malformed)
        })?;
    admission.validate()?;
    Ok(admission)
}

/// Bounded, fail-closed decode of one `session_started` frame.
///
/// # Errors
///
/// [`EvalRunSessionError`] naming the violated bound or rule.
pub fn decode_eval_run_session_started(
    frame: &[u8],
) -> Result<EvalRunSessionStartedV2, EvalRunSessionError> {
    let started: EvalRunSessionStartedV2 =
        decode_session_frame(frame, EvalRunSessionKindV2::SessionStarted, |frame| {
            serde_json::from_slice(frame).map_err(EvalRunSessionError::Malformed)
        })?;
    started.validate()?;
    Ok(started)
}

/// Bounded, fail-closed decode of one `preparation_phase` frame.
///
/// # Errors
///
/// [`EvalRunSessionError`] naming the violated bound or rule.
pub fn decode_eval_run_preparation_phase(
    frame: &[u8],
) -> Result<EvalRunPreparationPhaseV2, EvalRunSessionError> {
    let phase: EvalRunPreparationPhaseV2 =
        decode_session_frame(frame, EvalRunSessionKindV2::PreparationPhase, |frame| {
            serde_json::from_slice(frame).map_err(EvalRunSessionError::Malformed)
        })?;
    phase.validate()?;
    Ok(phase)
}

/// Bounded, fail-closed decode of one `preparation_progress` frame.
///
/// # Errors
///
/// [`EvalRunSessionError`] naming the violated bound or rule.
pub fn decode_eval_run_preparation_progress(
    frame: &[u8],
) -> Result<EvalRunPreparationProgressV2, EvalRunSessionError> {
    let progress: EvalRunPreparationProgressV2 =
        decode_session_frame(frame, EvalRunSessionKindV2::PreparationProgress, |frame| {
            serde_json::from_slice(frame).map_err(EvalRunSessionError::Malformed)
        })?;
    progress.validate()?;
    Ok(progress)
}

/// Shared envelope read for the session frames: bound, version, then kind.
///
/// The bound counts the frame's terminating LF, exactly as the encoders that
/// produce these frames reserve it and as the bounded reader that delivers them
/// counts it, so one accounting rule covers the whole session family.
fn decode_session_frame<T>(
    frame: &[u8],
    expected: EvalRunSessionKindV2,
    decode: impl FnOnce(&[u8]) -> Result<T, EvalRunSessionError>,
) -> Result<T, EvalRunSessionError> {
    let limit = crate::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES;
    if frame.len() + 1 > limit {
        return Err(EvalRunSessionError::Oversize {
            limit,
            actual: frame.len() + 1,
        });
    }
    let envelope: EvalRunSessionEnvelope<'_> = serde_json::from_slice(frame)?;
    if envelope.protocol_version != Some(u64::from(EVAL_RUN_REQUEST_PROTOCOL_VERSION)) {
        return Err(EvalRunSessionError::UnsupportedVersion {
            found: envelope.protocol_version,
        });
    }
    let kind_text = envelope
        .event
        .as_deref()
        .ok_or(EvalRunSessionError::MissingKind)?;
    let kind =
        EvalRunSessionKindV2::parse(kind_text).ok_or_else(|| EvalRunSessionError::UnknownKind {
            kind: kind_text.to_owned(),
        })?;
    if kind != expected
        && !(expected == EvalRunSessionKindV2::Admitted && kind == EvalRunSessionKindV2::Refused)
    {
        return Err(EvalRunSessionError::UnknownKind {
            kind: kind_text.to_owned(),
        });
    }
    decode(frame)
}

/// The fields every request frame carries, read before the strict decode.
/// Deliberately not `deny_unknown_fields`: the payload's own fields are unknown
/// here and are strictly decoded by the request's own struct.
#[derive(Deserialize)]
struct EvalRunRequestEnvelope {
    protocol_version: Option<u64>,
    intent: Option<EvalRunIntentEnvelope>,
}

/// The `intent` tag, read before the strict decode of the intent payload.
#[derive(Deserialize)]
struct EvalRunIntentEnvelope {
    operation: Option<String>,
}

/// The fields every session frame carries, read before the strict decode.
#[derive(Deserialize)]
struct EvalRunSessionEnvelope<'a> {
    protocol_version: Option<u64>,
    #[serde(borrow)]
    event: Option<std::borrow::Cow<'a, str>>,
}

/// Validate one path-like field's documented bound without interpreting it.
fn validate_path(what: &'static str, value: &str) -> Result<(), EvalRunRequestError> {
    if value.is_empty()
        || value.chars().count() > MAX_EVAL_RUN_PATH_CHARS
        || value.chars().any(char::is_control)
    {
        return Err(EvalRunRequestError::InvalidPath { what });
    }
    Ok(())
}

/// Whether every authored value that is present is finite.
///
/// An authored non-finite multiplier or allowance would make a phase budget
/// meaningless, so it is refused at the boundary rather than propagated.
fn all_finite(values: &[Option<f64>]) -> bool {
    values.iter().flatten().all(|value| value.is_finite())
}

/// Validate one name-like field's documented bound.
fn validate_name(what: &'static str, value: &str) -> Result<(), EvalRunRequestError> {
    if value.is_empty()
        || value.chars().count() > MAX_EVAL_RUN_ID_CHARS
        || value.chars().any(char::is_control)
    {
        return Err(EvalRunRequestError::InvalidName { what });
    }
    Ok(())
}

/// Validate one session-frame identity string's documented bound.
///
/// This request-side check rejects Cc only, while the terminal-side validator
/// for the same session id (`terminal.rs`) also rejects Cf/Zl/Zp. The two agree
/// today because the producer always derives the id as `eval-<32 hex>`; a
/// non-derived id would reach the stricter terminal check without this one
/// having screened it.
fn validate_session_name(what: &'static str, value: &str) -> Result<(), EvalRunSessionError> {
    if value.is_empty()
        || value.chars().count() > MAX_EVAL_RUN_ID_CHARS
        || value.chars().any(char::is_control)
    {
        return Err(EvalRunSessionError::InvalidText { what });
    }
    Ok(())
}

/// Validate one free-text field's documented bound.
fn validate_text(what: &'static str, value: &str) -> Result<(), EvalRunRequestError> {
    if value.chars().count() > MAX_EVAL_RUN_TEXT_CHARS || value.chars().any(char::is_control) {
        return Err(EvalRunRequestError::InvalidText { what });
    }
    Ok(())
}

/// Validate one lowercase hex SHA-256 digest.
fn validate_sha256(what: &'static str, value: &str) -> Result<(), EvalRunRequestError> {
    if !crate::model::wire::image::is_sha256_hex(value) {
        return Err(EvalRunRequestError::InvalidDigest { what });
    }
    Ok(())
}

/// Validate the private-input reference list: bound, then duplicates.
fn validate_private_inputs(refs: &[EvalRunPrivateInputRefV2]) -> Result<(), EvalRunRequestError> {
    if refs.len() > MAX_EVAL_RUN_PRIVATE_INPUTS {
        return Err(EvalRunRequestError::TooManyPrivateInputs {
            limit: MAX_EVAL_RUN_PRIVATE_INPUTS,
            count: refs.len(),
        });
    }
    let mut seen = BTreeSet::new();
    for reference in refs {
        match reference {
            EvalRunPrivateInputRefV2::Environment {
                phase,
                name,
                endpoint_profile_id,
            } => {
                validate_name("private input name", name)?;
                match (
                    phase,
                    endpoint_profile_id.as_ref().map(EvalRunTokenV2::as_str),
                ) {
                    (EvalRunPrivatePhaseV2::Credential, Some(id)) => {
                        validate_name("private input endpoint profile id", id)?;
                    }
                    (EvalRunPrivatePhaseV2::Credential, None) => {
                        return Err(EvalRunRequestError::CredentialWithoutProfile {
                            name: name.clone(),
                        });
                    }
                    (_, Some(_)) => {
                        return Err(EvalRunRequestError::ProfileOnNonCredential {
                            name: name.clone(),
                        });
                    }
                    (_, None) => {}
                }
            }
            EvalRunPrivateInputRefV2::EndpointExtra {
                endpoint_profile_id,
            }
            | EvalRunPrivateInputRefV2::ProfileUrls {
                endpoint_profile_id,
            } => {
                validate_path(
                    "private input endpoint profile token",
                    endpoint_profile_id.as_str(),
                )?;
            }
            EvalRunPrivateInputRefV2::AuthoredDocument { sha256 } => {
                validate_sha256("authored document digest", sha256)?;
            }
            EvalRunPrivateInputRefV2::ProfileModel {
                endpoint_profile_id,
            }
            | EvalRunPrivateInputRefV2::ProfilePath {
                endpoint_profile_id,
            } => {
                validate_path(
                    "private input endpoint profile token",
                    endpoint_profile_id.as_str(),
                )?;
            }
            EvalRunPrivateInputRefV2::Field { field: _ } => {}
            EvalRunPrivateInputRefV2::GitRepository
            | EvalRunPrivateInputRefV2::DatasetRepositories
            | EvalRunPrivateInputRefV2::AgentCommand
            | EvalRunPrivateInputRefV2::DatasetInstruction
            | EvalRunPrivateInputRefV2::SandboxImage => {}
        }
        let key = private_input_key(reference);
        if !seen.insert(key.clone()) {
            return Err(EvalRunRequestError::DuplicatePrivateInput { what: key });
        }
    }
    Ok(())
}

/// The canonical identity of one private-input reference, for duplicate
/// refusal. Two references with the same key would leave the child no way to
/// tell which value binds which field.
fn private_input_key(reference: &EvalRunPrivateInputRefV2) -> String {
    match reference {
        EvalRunPrivateInputRefV2::Environment {
            phase,
            name,
            endpoint_profile_id,
        } => match endpoint_profile_id {
            Some(id) => format!("environment:{}:{}:{name}", phase.as_str(), id.as_str()),
            None => format!("environment:{}:{name}", phase.as_str()),
        },
        EvalRunPrivateInputRefV2::EndpointExtra {
            endpoint_profile_id,
        } => format!("endpoint_extra:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateInputRefV2::ProfileUrls {
            endpoint_profile_id,
        } => format!("profile_urls:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateInputRefV2::GitRepository => "git_repository".to_owned(),
        EvalRunPrivateInputRefV2::DatasetRepositories => "dataset_repositories".to_owned(),
        EvalRunPrivateInputRefV2::AgentCommand => "agent_command".to_owned(),
        EvalRunPrivateInputRefV2::DatasetInstruction => "dataset_instruction".to_owned(),
        EvalRunPrivateInputRefV2::ProfileModel {
            endpoint_profile_id,
        } => format!("profile_model:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateInputRefV2::ProfilePath {
            endpoint_profile_id,
        } => format!("profile_path:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateInputRefV2::SandboxImage => "sandbox_image".to_owned(),
        EvalRunPrivateInputRefV2::Field { field } => format!("field:{}", field.as_str()),
        EvalRunPrivateInputRefV2::AuthoredDocument { sha256 } => {
            format!("authored_document:{sha256}")
        }
    }
}

/// Require exactly one reference satisfying `matches`.
///
/// A field with no reference would leave the child no binding for its value,
/// so the only way to satisfy it would be masked text or an ambient fallback —
/// refused here rather than at execution. A second reference is refused by
/// [`validate_private_inputs`] before this runs.
fn require_private_input(
    what: &'static str,
    name: &str,
    refs: &[EvalRunPrivateInputRefV2],
    matches: impl Fn(&EvalRunPrivateInputRefV2) -> bool,
) -> Result<(), EvalRunRequestError> {
    if refs.iter().filter(|reference| matches(reference)).count() == 1 {
        return Ok(());
    }
    Err(EvalRunRequestError::MissingPrivateInput {
        what,
        name: name.to_owned(),
    })
}

/// Refuse a reference for a field this request does not have.
fn refuse_private_input(
    what: &'static str,
    name: &str,
    refs: &[EvalRunPrivateInputRefV2],
    matches: impl Fn(&EvalRunPrivateInputRefV2) -> bool,
) -> Result<(), EvalRunRequestError> {
    if refs.iter().any(matches) {
        return Err(EvalRunRequestError::UnresolvedPrivateInput {
            what: format!("{what}:{name}"),
        });
    }
    Ok(())
}

/// Bind the dataset's private fields to their references.
///
/// A `git` package always carries a repository string; a Harbor dataset's
/// repository mapping is present exactly when the authored document authored
/// one, and its presence is what the reference records.
///
/// Every variant also admits exactly the whole-field references it carries, so
/// a reference naming a field the authored selection does not have is a
/// mismatched pair rather than a bound value: without this the child would be
/// handed a reference to a private value its intent never declared. The
/// requirements are checked before the refusals so a missing binding reports
/// the field it needs rather than an unrelated surplus one.
fn bind_dataset_private_fields(
    dataset: &EvalRunDatasetV2,
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    let is_git_repository = |reference: &EvalRunPrivateInputRefV2| {
        matches!(reference, EvalRunPrivateInputRefV2::GitRepository)
    };
    let is_dataset_repositories = |reference: &EvalRunPrivateInputRefV2| {
        matches!(reference, EvalRunPrivateInputRefV2::DatasetRepositories)
    };
    let is_dataset_instruction = |reference: &EvalRunPrivateInputRefV2| {
        matches!(reference, EvalRunPrivateInputRefV2::DatasetInstruction)
    };
    match dataset {
        EvalRunDatasetV2::Local => {
            require_field(EvalRunPrivateFieldV2::DatasetPath, refs)?;
            refuse_fields(
                &[
                    EvalRunPrivateFieldV2::DatasetGitRevision,
                    EvalRunPrivateFieldV2::DatasetGitPath,
                    EvalRunPrivateFieldV2::DatasetOpenlabOverlay,
                    EvalRunPrivateFieldV2::DatasetHarborLock,
                    EvalRunPrivateFieldV2::DatasetTasks,
                ],
                refs,
            )?;
            refuse_private_input("dataset.repository", "non-git", refs, is_git_repository)?;
            refuse_private_input(
                "dataset.repositories",
                "non-harbor",
                refs,
                is_dataset_repositories,
            )?;
            refuse_private_input(
                "dataset.instruction",
                "non-instruction",
                refs,
                is_dataset_instruction,
            )
        }
        EvalRunDatasetV2::Git => {
            require_private_input("dataset.repository", "git", refs, is_git_repository)?;
            require_field(EvalRunPrivateFieldV2::DatasetGitRevision, refs)?;
            require_field(EvalRunPrivateFieldV2::DatasetGitPath, refs)?;
            refuse_fields(
                &[
                    EvalRunPrivateFieldV2::DatasetPath,
                    EvalRunPrivateFieldV2::DatasetOpenlabOverlay,
                    EvalRunPrivateFieldV2::DatasetHarborLock,
                    EvalRunPrivateFieldV2::DatasetTasks,
                ],
                refs,
            )?;
            refuse_private_input("dataset.repositories", "git", refs, is_dataset_repositories)?;
            refuse_private_input(
                "dataset.instruction",
                "non-instruction",
                refs,
                is_dataset_instruction,
            )
        }
        EvalRunDatasetV2::Instruction => {
            require_private_input(
                "dataset.instruction",
                "instruction",
                refs,
                is_dataset_instruction,
            )?;
            refuse_fields(
                &[
                    EvalRunPrivateFieldV2::DatasetPath,
                    EvalRunPrivateFieldV2::DatasetGitRevision,
                    EvalRunPrivateFieldV2::DatasetGitPath,
                    EvalRunPrivateFieldV2::DatasetOpenlabOverlay,
                    EvalRunPrivateFieldV2::DatasetHarborLock,
                    EvalRunPrivateFieldV2::DatasetTasks,
                ],
                refs,
            )?;
            refuse_private_input("dataset.repository", "non-git", refs, is_git_repository)?;
            refuse_private_input(
                "dataset.repositories",
                "non-harbor",
                refs,
                is_dataset_repositories,
            )
        }
        EvalRunDatasetV2::Openlab { .. } => {
            require_field(EvalRunPrivateFieldV2::DatasetOpenlabOverlay, refs)?;
            require_field(EvalRunPrivateFieldV2::DatasetTasks, refs)?;
            refuse_fields(
                &[
                    EvalRunPrivateFieldV2::DatasetPath,
                    EvalRunPrivateFieldV2::DatasetGitRevision,
                    EvalRunPrivateFieldV2::DatasetGitPath,
                    EvalRunPrivateFieldV2::DatasetHarborLock,
                ],
                refs,
            )?;
            refuse_private_input("dataset.repository", "non-git", refs, is_git_repository)?;
            refuse_private_input(
                "dataset.repositories",
                "non-harbor",
                refs,
                is_dataset_repositories,
            )?;
            refuse_private_input(
                "dataset.instruction",
                "non-instruction",
                refs,
                is_dataset_instruction,
            )
        }
        EvalRunDatasetV2::Harbor { .. } => {
            require_field(EvalRunPrivateFieldV2::DatasetHarborLock, refs)?;
            require_field(EvalRunPrivateFieldV2::DatasetTasks, refs)?;
            refuse_fields(
                &[
                    EvalRunPrivateFieldV2::DatasetPath,
                    EvalRunPrivateFieldV2::DatasetGitRevision,
                    EvalRunPrivateFieldV2::DatasetGitPath,
                    EvalRunPrivateFieldV2::DatasetOpenlabOverlay,
                ],
                refs,
            )?;
            refuse_private_input("dataset.repository", "harbor", refs, is_git_repository)?;
            refuse_private_input(
                "dataset.instruction",
                "non-instruction",
                refs,
                is_dataset_instruction,
            )?;
            // Present or absent: the authored mapping's own emptiness decides,
            // and the reference records only that one was authored.
            Ok(())
        }
    }
}

/// Bind an external agent's argv to its reference.
///
/// The authored model refuses `agent.command` for a native agent, so the
/// reference is admitted only for `kind: external`; its presence records that
/// an argv was authored, which is what distinguishes absent from present.
fn bind_agent_command(
    agent: &EvalRunAgentV2,
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    let is_agent_command = |reference: &EvalRunPrivateInputRefV2| {
        matches!(reference, EvalRunPrivateInputRefV2::AgentCommand)
    };
    if agent.kind == EvalRunAgentKindV2::External {
        return Ok(());
    }
    refuse_private_input("agent.command", "native", refs, is_agent_command)
}

/// Require one `Environment` reference per declared variable name.
///
/// A name with no matching reference would leave the child no binding for its
/// value, so the only way to satisfy it would be masked text or an ambient
/// variable — both refused here rather than at execution.
fn bind_environment_names(
    what: &'static str,
    names: &[String],
    phase: EvalRunPrivatePhaseV2,
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    for name in names {
        validate_name("environment variable name", name)?;
        let bound = refs.iter().any(|reference| match reference {
            EvalRunPrivateInputRefV2::Environment {
                phase: bound_phase,
                name: bound_name,
                ..
            } => *bound_phase == phase && bound_name == name,
            _ => false,
        });
        if !bound {
            return Err(EvalRunRequestError::MissingPrivateInput {
                what,
                name: name.clone(),
            });
        }
    }
    Ok(())
}

/// Admit at most one `EndpointExtra` reference for one profile.
///
/// The authored `extra` is optional, so its reference's presence is what
/// records that the profile has one.
fn bind_endpoint_extras(
    endpoint_profile_id: &EvalRunTokenV2,
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    if refs
        .iter()
        .filter(|reference| {
            matches!(
                reference,
                EvalRunPrivateInputRefV2::EndpointExtra {
                    endpoint_profile_id: id
                } if id == endpoint_profile_id
            )
        })
        .count()
        <= 1
    {
        return Ok(());
    }
    Err(EvalRunRequestError::UnresolvedPrivateInput {
        what: format!("endpoint_profiles.extra:{}", endpoint_profile_id.as_str()),
    })
}

/// Refuse a profile-scoped reference naming a profile the request lacks.
fn refuse_unknown_profile_references(
    profiles: &BTreeMap<EvalRunTokenV2, EvalRunEndpointProfileV2>,
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    for reference in refs {
        let endpoint_profile_id = match reference {
            EvalRunPrivateInputRefV2::EndpointExtra {
                endpoint_profile_id,
            }
            | EvalRunPrivateInputRefV2::ProfileUrls {
                endpoint_profile_id,
            }
            | EvalRunPrivateInputRefV2::ProfileModel {
                endpoint_profile_id,
            }
            | EvalRunPrivateInputRefV2::ProfilePath {
                endpoint_profile_id,
            } => endpoint_profile_id,
            EvalRunPrivateInputRefV2::Environment {
                endpoint_profile_id: Some(endpoint_profile_id),
                ..
            } => endpoint_profile_id,
            _ => continue,
        };
        if !profiles.contains_key(endpoint_profile_id) {
            return Err(EvalRunRequestError::UnresolvedPrivateInput {
                what: format!("endpoint_profiles:{}", endpoint_profile_id.as_str()),
            });
        }
    }
    Ok(())
}

/// Require exactly one reference binding `field`.
fn require_field(
    field: EvalRunPrivateFieldV2,
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    if refs.iter().any(|reference| {
        matches!(reference, EvalRunPrivateInputRefV2::Field { field: bound } if *bound == field)
    }) {
        return Ok(());
    }
    Err(EvalRunRequestError::MissingPrivateInput {
        what: "authored field",
        name: field.as_str().to_owned(),
    })
}

/// Refuse a reference binding `field`.
fn refuse_field(
    field: EvalRunPrivateFieldV2,
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    if refs.iter().any(|reference| {
        matches!(reference, EvalRunPrivateInputRefV2::Field { field: bound } if *bound == field)
    }) {
        return Err(EvalRunRequestError::UnresolvedPrivateInput {
            what: field.as_str().to_owned(),
        });
    }
    Ok(())
}

/// Refuse every reference binding one of `fields`.
fn refuse_fields(
    fields: &[EvalRunPrivateFieldV2],
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    for field in fields {
        refuse_field(*field, refs)?;
    }
    Ok(())
}

/// Bind the sandbox section's private fields.
fn bind_sandbox_fields(
    sandbox: &Option<EvalRunSandboxV2>,
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    const SANDBOX: [EvalRunPrivateFieldV2; 4] = [
        EvalRunPrivateFieldV2::SandboxExtraDockerCompose,
        EvalRunPrivateFieldV2::SandboxWorkdir,
        EvalRunPrivateFieldV2::SandboxImageLedger,
        EvalRunPrivateFieldV2::SandboxSourceCache,
    ];
    if sandbox.is_some() {
        return Ok(());
    }
    refuse_fields(&SANDBOX, refs)
}

/// Bind the Kubernetes placement's private fields.
fn bind_kubernetes_fields(
    sandbox: &Option<EvalRunSandboxV2>,
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    const REQUIRED: [EvalRunPrivateFieldV2; 4] = [
        EvalRunPrivateFieldV2::KubernetesContext,
        EvalRunPrivateFieldV2::KubernetesNamespace,
        EvalRunPrivateFieldV2::KubernetesPreparedImages,
        EvalRunPrivateFieldV2::KubernetesHelper,
    ];
    const OPTIONAL: [EvalRunPrivateFieldV2; 2] = [
        EvalRunPrivateFieldV2::KubernetesImagePullSecrets,
        EvalRunPrivateFieldV2::KubernetesDindImage,
    ];
    let authored = sandbox.as_ref().is_some_and(|sandbox| sandbox.kubernetes);
    if authored {
        for field in REQUIRED {
            require_field(field, refs)?;
        }
        return Ok(());
    }
    refuse_fields(&REQUIRED, refs)?;
    refuse_fields(&OPTIONAL, refs)
}

/// Bind the agent section's private fields.
fn bind_agent_fields(
    agent: &EvalRunAgentV2,
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    if agent.kind == EvalRunAgentKindV2::External {
        // A keyless binding is optional; a provider takes its endpoint from the
        // profile instead, and the authored model refuses the two together.
        if agent.provider.is_some() {
            refuse_field(EvalRunPrivateFieldV2::AgentModelBinding, refs)?;
        }
    } else {
        refuse_field(EvalRunPrivateFieldV2::AgentModelBinding, refs)?;
    }
    if agent.has_version {
        return Ok(());
    }
    refuse_field(EvalRunPrivateFieldV2::AgentVersion, refs)
}

/// Require one profile-scoped credential binding per credential variable name.
///
/// The profile is part of the binding identity: two A/B profiles may name the
/// same credential variable, and without the profile their bindings would be
/// indistinguishable.
fn bind_profile_credentials(
    endpoint_profile_id: &EvalRunTokenV2,
    profile: &EvalRunEndpointProfileV2,
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    for name in credential_names(profile) {
        validate_name("credential variable name", &name)?;
        let bound = refs.iter().any(|reference| {
            matches!(
                reference,
                EvalRunPrivateInputRefV2::Environment {
                    phase: EvalRunPrivatePhaseV2::Credential,
                    name: bound_name,
                    endpoint_profile_id: Some(bound_id),
                } if bound_name == &name && bound_id == endpoint_profile_id
            )
        });
        if !bound {
            return Err(EvalRunRequestError::MissingPrivateInput {
                what: "endpoint_profiles credentials",
                name: format!("{}:{name}", endpoint_profile_id.as_str()),
            });
        }
    }
    Ok(())
}

/// Admit at most one `ProfilePath` reference for one profile.
///
/// The authored provider path is optional, so the reference's presence records
/// that one was authored.
fn bind_profile_path(
    endpoint_profile_id: &EvalRunTokenV2,
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    if refs
        .iter()
        .filter(|reference| {
            matches!(
                reference,
                EvalRunPrivateInputRefV2::ProfilePath {
                    endpoint_profile_id: id
                } if id == endpoint_profile_id
            )
        })
        .count()
        <= 1
    {
        return Ok(());
    }
    Err(EvalRunRequestError::UnresolvedPrivateInput {
        what: format!("endpoint_profiles.path:{}", endpoint_profile_id.as_str()),
    })
}

/// Admit a `SandboxImage` reference only when a sandbox was authored.
fn bind_sandbox_image(
    sandbox: &Option<EvalRunSandboxV2>,
    refs: &[EvalRunPrivateInputRefV2],
) -> Result<(), EvalRunRequestError> {
    if sandbox.is_some() {
        return Ok(());
    }
    refuse_private_input("sandbox.image", "absent", refs, |reference| {
        matches!(reference, EvalRunPrivateInputRefV2::SandboxImage)
    })
}

/// The credential variable names one profile names.
fn credential_names(profile: &EvalRunEndpointProfileV2) -> Vec<String> {
    let mut names = Vec::new();
    if let Some(name) = &profile.api_key_env {
        names.push(name.clone());
    }
    if let Some(name) = &profile.bearer_token_env {
        names.push(name.clone());
    }
    names.extend(profile.headers_env.values().cloned());
    names
}

/// Validate a capability map's bounded reasons.
fn validate_capabilities(map: &EvalRunCapabilityMapV2) -> Result<(), EvalRunSessionError> {
    for status in map.capabilities.values() {
        let reason = match status {
            EvalRunCapabilityStatusV2::Available => continue,
            EvalRunCapabilityStatusV2::Pending { reason }
            | EvalRunCapabilityStatusV2::Unsupported { reason }
            | EvalRunCapabilityStatusV2::Unavailable { reason } => reason,
        };
        let Some(detail) = reason.detail.as_deref() else {
            continue;
        };
        if detail.is_empty() {
            return Err(EvalRunSessionError::EmptyReasonDetail);
        }
        if detail.chars().count() > MAX_EVAL_RUN_REASON_CHARS
            || detail.chars().any(char::is_control)
        {
            return Err(EvalRunSessionError::InvalidText {
                what: "capability reason detail",
            });
        }
    }
    Ok(())
}

impl EvalRunSchemaV2 {
    /// The exact wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V1 => "aiperf.eval/1",
            Self::V2 => "aiperf.eval/2",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    const SESSION: &str = "session-7f3a";

    fn token(value: &str) -> EvalRunTokenV2 {
        EvalRunTokenV2::new(value).expect("a valid token")
    }

    fn private_refs() -> Vec<EvalRunPrivateInputRefV2> {
        vec![
            EvalRunPrivateInputRefV2::Environment {
                phase: EvalRunPrivatePhaseV2::Agent,
                name: "AGENT_TOKEN".to_owned(),
                endpoint_profile_id: None,
            },
            EvalRunPrivateInputRefV2::Environment {
                phase: EvalRunPrivatePhaseV2::Verifier,
                name: "AGENT_TOKEN".to_owned(),
                endpoint_profile_id: None,
            },
            EvalRunPrivateInputRefV2::Environment {
                phase: EvalRunPrivatePhaseV2::Credential,
                name: "OPENAI_API_KEY".to_owned(),
                endpoint_profile_id: Some(token("profile-0000")),
            },
            EvalRunPrivateInputRefV2::EndpointExtra {
                endpoint_profile_id: token("profile-0000"),
            },
            EvalRunPrivateInputRefV2::ProfileUrls {
                endpoint_profile_id: token("profile-0000"),
            },
            EvalRunPrivateInputRefV2::ProfileModel {
                endpoint_profile_id: token("profile-0000"),
            },
            EvalRunPrivateInputRefV2::Field {
                field: EvalRunPrivateFieldV2::RunDir,
            },
            EvalRunPrivateInputRefV2::Field {
                field: EvalRunPrivateFieldV2::Base,
            },
            EvalRunPrivateInputRefV2::Field {
                field: EvalRunPrivateFieldV2::DatasetHarborLock,
            },
            EvalRunPrivateInputRefV2::Field {
                field: EvalRunPrivateFieldV2::DatasetTasks,
            },
            EvalRunPrivateInputRefV2::Field {
                field: EvalRunPrivateFieldV2::ProfileIds,
            },
            EvalRunPrivateInputRefV2::AuthoredDocument {
                sha256: "a".repeat(64),
            },
        ]
    }

    fn execution() -> EvalRunExecutionFieldsV2 {
        EvalRunExecutionFieldsV2 {
            schema: EvalRunSchemaV2::V2,
            dataset: EvalRunDatasetV2::Harbor {
                fetch: false,
                max_source_bytes: u64::MAX,
                max_source_entries: usize::MAX,
                visibility: EvalRunDatasetVisibilityV2::Private,
                tasks: vec![token("task-0000")],
                selected_ordinals: None,
            },
            endpoint_profiles: BTreeMap::from([(
                token("profile-0000"),
                EvalRunEndpointProfileV2 {
                    endpoint_id: EvalRunEndpointIdV2::Chat,
                    streaming: true,
                    use_legacy_max_tokens: false,
                    api_key_env: Some("OPENAI_API_KEY".to_owned()),
                    auth_type: None,
                    bearer_token_env: None,
                    headers_env: BTreeMap::new(),
                    concurrency: Some(2),
                },
            )]),
            agent: EvalRunAgentV2 {
                env: vec!["AGENT_TOKEN".to_owned()],
                kind: EvalRunAgentKindV2::Native,
                preset: Some(EvalRunAgentPresetV2::AiperfShellV1),
                limits: EvalRunLimitsV2 {
                    model_calls: Some(200),
                    ..EvalRunLimitsV2::default()
                },
                sampling: Some(EvalRunSamplingV2 {
                    temperature: Some(0.0),
                    max_output_tokens: None,
                }),
                delegation: None,
                provider: None,
                has_version: false,
            },
            verifier: EvalRunVerifierV2 {
                env: vec!["AGENT_TOKEN".to_owned()],
            },
            sandbox: Some(EvalRunSandboxV2 {
                force_build: false,
                kubernetes: false,
                backend: EvalRunSandboxBackendV2::Auto,
                verify: VerifyMode::Authored,
                verifier_egress: VerifierEgress::Authored,
                offline_images: None,
            }),
            run: Some(EvalRunRunSectionV2 {
                repetitions: 2,
                order: EvalRunRunOrderV2::Interleaved,
                seed: 7,
                retry: EvalRunRetryV2::default(),
                concurrency: EvalRunConcurrencyV2::default(),
                budgets: None,
                timeout_multipliers: None,
            }),
            capture: None,
        }
    }

    fn fresh_request() -> EvalRunRequestV2 {
        EvalRunRequestV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            session_id: SESSION.to_owned(),
            run_dir_ref: Some(token("run-dir")),
            base_ref: Some(token("base")),
            intent: EvalRunIntentV2::Run(EvalRunFreshIntentV2 {
                source: EvalRunAuthoredSourceV2::Document,
                execution: execution(),
                task_environment: vec!["HARBOR_HOST_TOKEN".to_owned()],
                private_inputs: {
                    let mut refs = private_refs();
                    refs.push(EvalRunPrivateInputRefV2::Environment {
                        phase: EvalRunPrivatePhaseV2::Task,
                        name: "HARBOR_HOST_TOKEN".to_owned(),
                        endpoint_profile_id: None,
                    });
                    refs
                },
            }),
            presentation: EvalRunPresentationV2 {
                ui: EvalRunUiV2::Dashboard,
                is_explicit: true,
            },
            web: true,
        }
    }

    /// Replace the dataset selection and drop the whole-field references the
    /// previous variant declared.
    ///
    /// Every dataset variant admits exactly its own private fields, so a test
    /// that switches variants must switch the bindings with it: keeping the old
    /// variant's references would be the mismatched pair the contract refuses.
    fn select_dataset(request: &mut EvalRunRequestV2, dataset: EvalRunDatasetV2) {
        let EvalRunIntentV2::Run(intent) = &mut request.intent else {
            panic!("a fresh request is a run intent")
        };
        intent.execution.dataset = dataset;
        intent.private_inputs.retain(|reference| {
            !matches!(
                reference,
                EvalRunPrivateInputRefV2::Field { field }
                    if matches!(
                        field,
                        EvalRunPrivateFieldV2::DatasetPath
                            | EvalRunPrivateFieldV2::DatasetGitRevision
                            | EvalRunPrivateFieldV2::DatasetGitPath
                            | EvalRunPrivateFieldV2::DatasetOpenlabOverlay
                            | EvalRunPrivateFieldV2::DatasetHarborLock
                            | EvalRunPrivateFieldV2::DatasetTasks
                    )
            )
        });
    }

    fn retained_request(operation: EvalRunOperationV2) -> EvalRunRequestV2 {
        let intent = EvalRunRetainedIntentV2 {
            source: EvalRunAuthoredSourceV2::Document,
            task_environment: Vec::new(),
            private_inputs: vec![
                EvalRunPrivateInputRefV2::Environment {
                    phase: EvalRunPrivatePhaseV2::Credential,
                    name: "OPENAI_API_KEY".to_owned(),
                    endpoint_profile_id: Some(token("profile-0000")),
                },
                EvalRunPrivateInputRefV2::Field {
                    field: EvalRunPrivateFieldV2::RunDir,
                },
                EvalRunPrivateInputRefV2::Field {
                    field: EvalRunPrivateFieldV2::Base,
                },
            ],
        };
        EvalRunRequestV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            session_id: SESSION.to_owned(),
            run_dir_ref: Some(token("run-dir")),
            base_ref: Some(token("base")),
            intent: match operation {
                EvalRunOperationV2::Resume => EvalRunIntentV2::Resume(intent),
                EvalRunOperationV2::Regrade => EvalRunIntentV2::Regrade(intent),
                EvalRunOperationV2::Run => panic!("a retained request is resume or regrade"),
            },
            presentation: EvalRunPresentationV2 {
                ui: EvalRunUiV2::Simple,
                is_explicit: false,
            },
            web: false,
        }
    }

    /// One admitted root receipt, Unix arm.
    fn root_receipt() -> EvalRunRootReceiptV2 {
        EvalRunRootReceiptV2 {
            run_dir_ref: token("run-dir"),
            disposition: EvalRunRootDispositionV2::Fresh,
            identity: EvalRunRootIdentityV2::Unix {
                device: 2_048,
                inode: 1_234_567,
            },
        }
    }

    fn planned() -> EvalRunPlannedV2 {
        EvalRunPlannedV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunSessionKindV2::Planned,
            session_id: SESSION.to_owned(),
            session_ordinal: 0,
            route: EvalRunRouteV2::Scheduled,
            plan_digest: Some("d".repeat(64)),
            eval_run_id: Some(format!("run-{}", "d".repeat(64))),
            presenter: EvalRunPresenterMetadataV2 {
                profiles: vec!["bf16".to_owned()],
                // The subtitle is refused while its projection is unproven, so
                // the fixture omits it rather than pinning a value the contract
                // will not carry.
                subtitle: None,
            },
            capabilities: EvalRunCapabilityMapV2 {
                capabilities: BTreeMap::from([
                    (
                        EvalRunCapabilityV2::CommittedLifecycle,
                        EvalRunCapabilityStatusV2::Available,
                    ),
                    (
                        EvalRunCapabilityV2::TokenDeltas,
                        EvalRunCapabilityStatusV2::Unsupported {
                            reason: EvalRunTypedReasonV2 {
                                code: EvalRunReasonCodeV2::AgentKindUnsupported,
                                detail: Some(
                                    "external agents settle after the agent phase".to_owned(),
                                ),
                            },
                        },
                    ),
                ]),
            },
            root_receipt: root_receipt(),
        }
    }

    #[test]
    fn every_operation_and_route_spelling_parses_and_no_other_does() {
        assert_eq!(EvalRunOperationV2::ALL.len(), 3);
        for operation in EvalRunOperationV2::ALL {
            assert_eq!(
                EvalRunOperationV2::parse(operation.as_str()),
                Some(operation)
            );
        }
        assert_eq!(EvalRunRouteV2::ALL.len(), 3);
        for route in EvalRunRouteV2::ALL {
            assert_eq!(EvalRunRouteV2::parse(route.as_str()), Some(route));
        }
        for unknown in ["", "execute", "SUITE", "single", "retained"] {
            assert_eq!(EvalRunOperationV2::parse(unknown), None, "{unknown:?}");
            assert_eq!(EvalRunRouteV2::parse(unknown), None, "{unknown:?}");
        }
    }

    #[test]
    fn every_intent_round_trips_through_its_encoded_request() {
        for request in [
            fresh_request(),
            retained_request(EvalRunOperationV2::Resume),
            retained_request(EvalRunOperationV2::Regrade),
        ] {
            let encoded = request.encode().expect("encodes");
            let frame: Value = serde_json::from_str(&encoded).expect("valid json");
            assert_eq!(frame["protocol_version"], 2);
            assert_eq!(
                frame["intent"]["operation"],
                request.intent.operation().as_str()
            );
            let decoded = decode_eval_run_request(encoded.as_bytes()).expect("decodes");
            assert_eq!(decoded, request, "{encoded}");
        }
    }

    #[test]
    fn a_request_carries_no_route_field_and_no_open_json_field() {
        let encoded = fresh_request().encode().expect("encodes");
        let frame: Value = serde_json::from_str(&encoded).expect("valid json");
        assert!(frame.get("route").is_none(), "{frame}");
        assert!(frame["intent"].get("route").is_none(), "{frame}");
        // The authored `extra` object never becomes a request field.
        let profile = &frame["intent"]["execution"]["endpoint_profiles"]["bf16"];
        assert!(profile.get("extra").is_none(), "{profile}");
        // Nor do the fields whose whole value travels privately.
        assert!(profile.get("urls").is_none(), "{profile}");
        assert!(
            frame["intent"]["execution"]["agent"]
                .get("command")
                .is_none(),
            "{frame}"
        );
        assert!(
            frame["intent"]["execution"]["dataset"]
                .get("repositories")
                .is_none(),
            "{frame}"
        );
        // Environment values are names, never values.
        assert_eq!(
            frame["intent"]["execution"]["agent"]["env"],
            json!(["AGENT_TOKEN"])
        );
        // The invocation identity is on the wire; the suite identity is not.
        assert_eq!(frame["session_id"], SESSION);
    }

    #[test]
    fn unknown_fields_and_unknown_tags_are_refused() {
        let encoded = fresh_request().encode().expect("encodes");
        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["unexpected"] = json!("x");
        assert!(matches!(
            decode_eval_run_request(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunRequestError::Malformed(_))
        ));

        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["intent"]["operation"] = json!("execute");
        assert!(matches!(
            decode_eval_run_request(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunRequestError::UnknownOperation { operation }) if operation == "execute"
        ));

        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["intent"]["execution"]["dataset"]["kind"] = json!("harbour");
        assert!(matches!(
            decode_eval_run_request(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunRequestError::Malformed(_))
        ));

        // An unknown field inside a struct-variant payload is refused too: the
        // closed vocabulary is not a licence for an open nested object.
        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["intent"]["execution"]["dataset"]["unexpected"] = json!("x");
        assert!(matches!(
            decode_eval_run_request(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunRequestError::Malformed(_))
        ));

        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["intent"]["private_inputs"][0]["unexpected"] = json!("x");
        assert!(matches!(
            decode_eval_run_request(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunRequestError::Malformed(_))
        ));

        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame.as_object_mut().expect("object").remove("intent");
        assert!(matches!(
            decode_eval_run_request(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunRequestError::MissingOperation)
        ));
    }

    #[test]
    fn unknown_schema_versions_are_refused() {
        let encoded = fresh_request().encode().expect("encodes");
        for version in [json!(1), json!(3), json!(null)] {
            let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
            frame["protocol_version"] = version.clone();
            assert!(
                matches!(
                    decode_eval_run_request(&serde_json::to_vec(&frame).expect("re-encodes")),
                    Err(EvalRunRequestError::UnsupportedVersion { .. })
                ),
                "{version} must be refused"
            );
        }
        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["intent"]["execution"]["schema"] = json!("aiperf.eval/3");
        assert!(matches!(
            decode_eval_run_request(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunRequestError::Malformed(_))
        ));
    }

    #[test]
    fn duplicate_fields_are_refused() {
        let encoded = fresh_request().encode().expect("encodes");
        // A duplicated top-level field.
        let duplicated = encoded.replacen(
            "\"run_dir_ref\":\"run-dir\"",
            "\"run_dir_ref\":\"run-dir\",\"run_dir_ref\":\"other\"",
            1,
        );
        assert!(matches!(
            decode_eval_run_request(duplicated.as_bytes()),
            Err(EvalRunRequestError::Malformed(_))
        ));
        // A duplicated nested field.
        let duplicated = encoded.replacen(
            "\"streaming\":true",
            "\"streaming\":true,\"streaming\":false",
            1,
        );
        assert!(matches!(
            decode_eval_run_request(duplicated.as_bytes()),
            Err(EvalRunRequestError::Malformed(_))
        ));
    }

    #[test]
    fn missing_required_fields_are_refused() {
        let encoded = fresh_request().encode().expect("encodes");
        // The location references are optional (print-config carries none), so
        // the required fields are the invocation identity and the intent.
        for field in ["session_id", "presentation", "web"] {
            let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
            frame.as_object_mut().expect("object").remove(field);
            assert!(
                matches!(
                    decode_eval_run_request(&serde_json::to_vec(&frame).expect("re-encodes")),
                    Err(EvalRunRequestError::Malformed(_))
                ),
                "{field} must be required"
            );
        }
        // The intent is refused earlier, by the operation discriminator the
        // decoder reads before the strict payload.
        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame.as_object_mut().expect("object").remove("intent");
        assert!(matches!(
            decode_eval_run_request(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunRequestError::MissingOperation)
        ));
    }

    #[test]
    fn malformed_and_oversized_input_fail_closed() {
        assert!(matches!(
            decode_eval_run_request(b"not json"),
            Err(EvalRunRequestError::Malformed(_))
        ));
        let frame = vec![b' '; MAX_EVAL_RUN_REQUEST_BYTES + 1];
        assert!(matches!(
            decode_eval_run_request(&frame),
            Err(EvalRunRequestError::Oversize { .. })
        ));
    }

    #[test]
    fn an_unsafe_token_or_name_is_refused() {
        // A reference without its private binding, and a binding without its
        // reference, are mismatched pairs.
        let mut request = fresh_request();
        request.run_dir_ref = None;
        assert!(matches!(
            request.validate(),
            Err(EvalRunRequestError::UnresolvedPrivateInput { .. })
        ));
        let mut request = fresh_request();
        request.base_ref = None;
        assert!(matches!(
            request.validate(),
            Err(EvalRunRequestError::UnresolvedPrivateInput { .. })
        ));
        // An unsafe token is refused at construction, so it can never reach
        // the wire.
        for unsafe_token in ["", "bad\nvalue"] {
            assert!(matches!(
                EvalRunTokenV2::new(unsafe_token),
                Err(EvalRunRequestError::InvalidToken)
            ));
        }
        let mut request = fresh_request();
        if let EvalRunIntentV2::Run(intent) = &mut request.intent {
            intent.execution.agent.env = vec![String::new()];
        }
        assert!(matches!(
            request.validate(),
            Err(EvalRunRequestError::InvalidName { .. })
        ));
    }

    #[test]
    fn duplicate_and_unresolved_private_inputs_are_refused() {
        let mut request = fresh_request();
        if let EvalRunIntentV2::Run(intent) = &mut request.intent {
            intent
                .private_inputs
                .push(EvalRunPrivateInputRefV2::Environment {
                    phase: EvalRunPrivatePhaseV2::Agent,
                    name: "AGENT_TOKEN".to_owned(),
                    endpoint_profile_id: None,
                });
        }
        assert!(matches!(
            request.validate(),
            Err(EvalRunRequestError::DuplicatePrivateInput { what })
                if what == "environment:agent:AGENT_TOKEN"
        ));

        let mut request = fresh_request();
        if let EvalRunIntentV2::Run(intent) = &mut request.intent {
            intent
                .private_inputs
                .push(EvalRunPrivateInputRefV2::EndpointExtra {
                    endpoint_profile_id: token("profile-0001"),
                });
        }
        assert!(matches!(
            request.validate(),
            Err(EvalRunRequestError::UnresolvedPrivateInput { .. })
        ));

        // A profile reference naming a profile the request does not have.
        let mut request = fresh_request();
        if let EvalRunIntentV2::Run(intent) = &mut request.intent {
            intent
                .private_inputs
                .push(EvalRunPrivateInputRefV2::ProfileUrls {
                    endpoint_profile_id: token("profile-0001"),
                });
        }
        assert!(matches!(
            request.validate(),
            Err(EvalRunRequestError::UnresolvedPrivateInput { .. })
        ));

        // A dataset field this dataset does not have: a Harbor dataset has no
        // `repository` string.
        let mut request = fresh_request();
        if let EvalRunIntentV2::Run(intent) = &mut request.intent {
            intent
                .private_inputs
                .push(EvalRunPrivateInputRefV2::GitRepository);
            for field in [
                EvalRunPrivateFieldV2::DatasetGitRevision,
                EvalRunPrivateFieldV2::DatasetGitPath,
            ] {
                intent
                    .private_inputs
                    .push(EvalRunPrivateInputRefV2::Field { field });
            }
        }
        assert!(matches!(
            request.validate(),
            Err(EvalRunRequestError::UnresolvedPrivateInput { .. })
        ));

        // A native agent has no authored argv.
        let mut request = fresh_request();
        if let EvalRunIntentV2::Run(intent) = &mut request.intent {
            intent
                .private_inputs
                .push(EvalRunPrivateInputRefV2::AgentCommand);
        }
        assert!(matches!(
            request.validate(),
            Err(EvalRunRequestError::UnresolvedPrivateInput { .. })
        ));

        let mut request = fresh_request();
        if let EvalRunIntentV2::Run(intent) = &mut request.intent {
            intent
                .private_inputs
                .push(EvalRunPrivateInputRefV2::AuthoredDocument {
                    sha256: "not-a-digest".to_owned(),
                });
        }
        assert!(matches!(
            request.validate(),
            Err(EvalRunRequestError::InvalidDigest { .. })
        ));
    }

    #[test]
    fn an_inline_instruction_requires_its_private_binding_and_crosses_nothing() {
        let mut request = fresh_request();
        select_dataset(&mut request, EvalRunDatasetV2::Instruction);
        assert!(matches!(
            request.validate(),
            Err(EvalRunRequestError::MissingPrivateInput {
                what: "dataset.instruction",
                ..
            })
        ));
        if let EvalRunIntentV2::Run(intent) = &mut request.intent {
            intent
                .private_inputs
                .push(EvalRunPrivateInputRefV2::DatasetInstruction);
        }
        let encoded = request.encode().expect("an instruction dataset encodes");
        // The dataset's `kind` tag and the reference's own kind are on the wire;
        // the authored prose is not.
        assert!(
            !encoded.contains("Solve alpha"),
            "the authored prose must not appear on the wire: {encoded}"
        );
        assert!(
            encoded.contains("\"kind\":\"instruction\""),
            "the dataset selection is still identified: {encoded}"
        );
    }

    #[test]
    fn a_git_dataset_requires_its_repository_binding() {
        let mut request = fresh_request();
        select_dataset(&mut request, EvalRunDatasetV2::Git);
        assert!(matches!(
            request.validate(),
            Err(EvalRunRequestError::MissingPrivateInput {
                what: "dataset.repository",
                ..
            })
        ));
        if let EvalRunIntentV2::Run(intent) = &mut request.intent {
            intent
                .private_inputs
                .push(EvalRunPrivateInputRefV2::GitRepository);
            for field in [
                EvalRunPrivateFieldV2::DatasetGitRevision,
                EvalRunPrivateFieldV2::DatasetGitPath,
            ] {
                intent
                    .private_inputs
                    .push(EvalRunPrivateInputRefV2::Field { field });
            }
        }
        request
            .validate()
            .expect("a git dataset with its repository binding is admitted");
    }

    #[test]
    fn an_external_agent_command_binding_is_admitted_only_for_an_external_agent() {
        let mut request = fresh_request();
        if let EvalRunIntentV2::Run(intent) = &mut request.intent {
            intent.execution.agent.kind = EvalRunAgentKindV2::External;
            intent.execution.agent.preset = None;
            intent.execution.agent.sampling = None;
            intent
                .private_inputs
                .push(EvalRunPrivateInputRefV2::AgentCommand);
        }
        request
            .validate()
            .expect("an external agent admits its argv binding");
    }

    #[test]
    fn too_many_private_inputs_are_refused() {
        let mut request = fresh_request();
        if let EvalRunIntentV2::Run(intent) = &mut request.intent {
            intent.private_inputs = (0..=MAX_EVAL_RUN_PRIVATE_INPUTS)
                .map(|index| EvalRunPrivateInputRefV2::Environment {
                    phase: EvalRunPrivatePhaseV2::Task,
                    name: format!("VAR_{index}"),
                    endpoint_profile_id: None,
                })
                .collect();
        }
        assert!(matches!(
            request.validate(),
            Err(EvalRunRequestError::TooManyPrivateInputs { .. })
        ));
    }

    #[test]
    fn encode_refuses_a_request_that_violates_its_own_rules() {
        let mut request = fresh_request();
        request.protocol_version = 3;
        assert!(matches!(
            request.encode(),
            Err(EvalRunRequestError::UnsupportedVersion { .. })
        ));
        let mut request = fresh_request();
        if let EvalRunIntentV2::Run(intent) = &mut request.intent {
            intent.execution.run = Some(EvalRunRunSectionV2 {
                repetitions: 0,
                order: EvalRunRunOrderV2::Interleaved,
                seed: 0,
                retry: EvalRunRetryV2::default(),
                concurrency: EvalRunConcurrencyV2::default(),
                budgets: None,
                timeout_multipliers: None,
            });
        }
        assert!(matches!(
            request.encode(),
            Err(EvalRunRequestError::InvalidNumber {
                what: "run.repetitions"
            })
        ));
    }

    #[test]
    fn a_planned_frame_round_trips_and_refuses_unknown_kinds() {
        let planned = planned();
        let encoded = planned.encode().expect("encodes");
        let frame: Value = serde_json::from_str(&encoded).expect("valid json");
        assert_eq!(frame["event"], "planned");
        assert_eq!(frame["route"], "scheduled");
        assert_eq!(
            decode_eval_run_planned(encoded.as_bytes()).expect("decodes"),
            planned
        );

        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["event"] = json!("plan");
        assert!(matches!(
            decode_eval_run_planned(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunSessionError::UnknownKind { kind }) if kind == "plan"
        ));

        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["route"] = json!("fallback");
        assert!(matches!(
            decode_eval_run_planned(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunSessionError::Malformed(_))
        ));

        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["plan_digest"] = json!("short");
        assert!(matches!(
            decode_eval_run_planned(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunSessionError::InvalidDigest { .. })
        ));

        let mut frame: Value = serde_json::from_str(&encoded).expect("valid json");
        frame["extra"] = json!(1);
        assert!(matches!(
            decode_eval_run_planned(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunSessionError::Malformed(_))
        ));

        let oversized =
            vec![b' '; crate::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES + 1];
        assert!(matches!(
            decode_eval_run_planned(&oversized),
            Err(EvalRunSessionError::Oversize { .. })
        ));
    }

    #[test]
    fn only_a_matching_acknowledgement_authorizes_execution() {
        let planned = planned();
        let admitted = EvalRunAdmissionV2::Admitted {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            session_id: SESSION.to_owned(),
            session_ordinal: 1,
            planned_ordinal: 0,
            route: EvalRunRouteV2::Scheduled,
            plan_digest: "d".repeat(64),
            root_receipt: root_receipt(),
        };
        admitted
            .authorizes(&planned)
            .expect("a matching ack admits");
        let encoded = admitted.encode().expect("encodes");
        assert_eq!(
            decode_eval_run_admission(encoded.as_bytes()).expect("decodes"),
            admitted
        );

        // Another invocation's acknowledgement never admits this session.
        let wrong_session = EvalRunAdmissionV2::Admitted {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            session_id: "session-other".to_owned(),
            session_ordinal: 1,
            planned_ordinal: 0,
            route: EvalRunRouteV2::Scheduled,
            plan_digest: "d".repeat(64),
            root_receipt: root_receipt(),
        };
        assert!(matches!(
            wrong_session.authorizes(&planned),
            Err(EvalRunSessionError::AdmissionSessionMismatch)
        ));

        // An acknowledgement of a different planned frame never admits this one.
        let wrong_ordinal = EvalRunAdmissionV2::Admitted {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            session_id: SESSION.to_owned(),
            session_ordinal: 1,
            planned_ordinal: 7,
            route: EvalRunRouteV2::Scheduled,
            plan_digest: "d".repeat(64),
            root_receipt: root_receipt(),
        };
        assert!(matches!(
            wrong_ordinal.authorizes(&planned),
            Err(EvalRunSessionError::AdmissionOrdinalMismatch { .. })
        ));

        let wrong_route = EvalRunAdmissionV2::Admitted {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            session_id: SESSION.to_owned(),
            session_ordinal: 1,
            planned_ordinal: 0,
            route: EvalRunRouteV2::SingleTrial,
            plan_digest: "d".repeat(64),
            root_receipt: root_receipt(),
        };
        assert!(matches!(
            wrong_route.authorizes(&planned),
            Err(EvalRunSessionError::AdmissionRouteMismatch { .. })
        ));

        let wrong_digest = EvalRunAdmissionV2::Admitted {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            session_id: SESSION.to_owned(),
            session_ordinal: 1,
            planned_ordinal: 0,
            route: EvalRunRouteV2::Scheduled,
            plan_digest: "e".repeat(64),
            root_receipt: root_receipt(),
        };
        assert!(matches!(
            wrong_digest.authorizes(&planned),
            Err(EvalRunSessionError::AdmissionPlanMismatch)
        ));

        // An admitted plan with no frozen identity authorizes nothing.
        let mut absent_plan = planned.clone();
        absent_plan.plan_digest = None;
        absent_plan.eval_run_id = None;
        assert!(matches!(
            admitted.authorizes(&absent_plan),
            Err(EvalRunSessionError::AdmissionPlanAbsent)
        ));

        // The receipt is compared whole. A different reference, a different
        // disposition, and the same reference with a substituted identity are
        // each a mismatch: the last is exactly the root substitution the fence
        // exists to catch, and session/ordinal/route/digest all still match.
        let mut wrong_reference = admitted.clone();
        let EvalRunAdmissionV2::Admitted {
            root_receipt: receipt,
            ..
        } = &mut wrong_reference
        else {
            panic!("admitted")
        };
        receipt.run_dir_ref = token("run-dir-other");
        assert!(matches!(
            wrong_reference.authorizes(&planned),
            Err(EvalRunSessionError::AdmissionRootReferenceMismatch)
        ));

        let mut wrong_disposition = admitted.clone();
        let EvalRunAdmissionV2::Admitted {
            root_receipt: receipt,
            ..
        } = &mut wrong_disposition
        else {
            panic!("admitted")
        };
        receipt.disposition = EvalRunRootDispositionV2::Retained;
        assert!(matches!(
            wrong_disposition.authorizes(&planned),
            Err(EvalRunSessionError::AdmissionRootDispositionMismatch { .. })
        ));

        let mut substituted_root = admitted.clone();
        let EvalRunAdmissionV2::Admitted {
            root_receipt: receipt,
            ..
        } = &mut substituted_root
        else {
            panic!("admitted")
        };
        receipt.identity = EvalRunRootIdentityV2::Unix {
            device: 2_048,
            inode: 7_654_321,
        };
        assert!(matches!(
            substituted_root.authorizes(&planned),
            Err(EvalRunSessionError::AdmissionRootIdentityMismatch)
        ));

        // The Windows arm is a first-class identity, not a placeholder: it
        // round-trips and is compared like the Unix one.
        let mut windows_planned = planned.clone();
        windows_planned.root_receipt.identity = EvalRunRootIdentityV2::Windows {
            volume_serial: 0x1234_5678,
            file_id: "0123456789abcdef0123456789abcdef".to_owned(),
        };
        let mut windows_admitted = admitted.clone();
        let EvalRunAdmissionV2::Admitted {
            root_receipt: receipt,
            ..
        } = &mut windows_admitted
        else {
            panic!("admitted")
        };
        receipt.identity = windows_planned.root_receipt.identity.clone();
        windows_admitted
            .authorizes(&windows_planned)
            .expect("a matching Windows-arm receipt admits");

        let refused = EvalRunAdmissionV2::Refused {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            session_id: SESSION.to_owned(),
            session_ordinal: 1,
            planned_ordinal: 0,
            route: EvalRunRouteV2::Scheduled,
            plan_digest: Some("d".repeat(64)),
            root_receipt: Some(root_receipt()),
            reason: "listener refused".to_owned(),
        };
        assert!(matches!(
            refused.authorizes(&planned),
            Err(EvalRunSessionError::RefusedByParent)
        ));
        let encoded = refused.encode().expect("encodes");
        assert_eq!(
            decode_eval_run_admission(encoded.as_bytes()).expect("decodes"),
            refused
        );
    }

    /// A refusal is the child's own typed refusal only when it is correlated to
    /// the exact planned frame; a mismatched reply stays a boundary fault.
    #[test]
    fn only_a_correlated_refusal_is_the_parents_answer() {
        let planned = planned();
        let refused = EvalRunAdmissionV2::Refused {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            session_id: SESSION.to_owned(),
            session_ordinal: 1,
            planned_ordinal: 0,
            route: EvalRunRouteV2::Scheduled,
            plan_digest: Some("d".repeat(64)),
            root_receipt: Some(root_receipt()),
            reason: "the run location's identity does not match the receipt".to_owned(),
        };
        refused
            .refuses(&planned)
            .expect("a correlated refusal answers this plan");

        // An acknowledgement is not a refusal.
        let admitted = EvalRunAdmissionV2::Admitted {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            session_id: SESSION.to_owned(),
            session_ordinal: 1,
            planned_ordinal: 0,
            route: EvalRunRouteV2::Scheduled,
            plan_digest: "d".repeat(64),
            root_receipt: root_receipt(),
        };
        assert!(matches!(
            admitted.refuses(&planned),
            Err(EvalRunSessionError::NotARefusal)
        ));

        // Another invocation's refusal, another planned frame and another route
        // are each a mismatched reply rather than this session's answer.
        let mut wrong_session = refused.clone();
        let EvalRunAdmissionV2::Refused { session_id, .. } = &mut wrong_session else {
            panic!("refused")
        };
        *session_id = "session-other".to_owned();
        assert!(matches!(
            wrong_session.refuses(&planned),
            Err(EvalRunSessionError::AdmissionSessionMismatch)
        ));
        let mut wrong_ordinal = refused.clone();
        let EvalRunAdmissionV2::Refused {
            planned_ordinal, ..
        } = &mut wrong_ordinal
        else {
            panic!("refused")
        };
        *planned_ordinal = 7;
        assert!(matches!(
            wrong_ordinal.refuses(&planned),
            Err(EvalRunSessionError::AdmissionOrdinalMismatch { .. })
        ));
        let mut wrong_route = refused.clone();
        let EvalRunAdmissionV2::Refused { route, .. } = &mut wrong_route else {
            panic!("refused")
        };
        *route = EvalRunRouteV2::SingleTrial;
        assert!(matches!(
            wrong_route.refuses(&planned),
            Err(EvalRunSessionError::AdmissionRouteMismatch { .. })
        ));

        // A refusal's digest and receipt are optional echoes: an absent one is
        // not a mismatch, and a present one that disagrees is.
        let mut bare = refused.clone();
        let EvalRunAdmissionV2::Refused {
            plan_digest,
            root_receipt,
            ..
        } = &mut bare
        else {
            panic!("refused")
        };
        *plan_digest = None;
        *root_receipt = None;
        bare.refuses(&planned)
            .expect("a refusal that echoes nothing is still correlated");

        let mut wrong_digest = refused.clone();
        let EvalRunAdmissionV2::Refused { plan_digest, .. } = &mut wrong_digest else {
            panic!("refused")
        };
        *plan_digest = Some("e".repeat(64));
        assert!(matches!(
            wrong_digest.refuses(&planned),
            Err(EvalRunSessionError::AdmissionPlanMismatch)
        ));

        let mut substituted_root = refused.clone();
        let EvalRunAdmissionV2::Refused {
            root_receipt: receipt,
            ..
        } = &mut substituted_root
        else {
            panic!("refused")
        };
        receipt.as_mut().expect("echoed").identity = EvalRunRootIdentityV2::Unix {
            device: 2_048,
            inode: 7_654_321,
        };
        assert!(matches!(
            substituted_root.refuses(&planned),
            Err(EvalRunSessionError::AdmissionRootIdentityMismatch)
        ));
    }

    #[test]
    fn both_root_identity_kinds_round_trip_and_are_compared() {
        for identity in [
            EvalRunRootIdentityV2::Unix {
                device: 2_048,
                inode: 0,
            },
            EvalRunRootIdentityV2::Windows {
                volume_serial: u64::MAX,
                file_id: "0".repeat(32),
            },
        ] {
            let receipt = EvalRunRootReceiptV2 {
                run_dir_ref: token("run-dir"),
                disposition: EvalRunRootDispositionV2::Retained,
                identity: identity.clone(),
            };
            receipt
                .validate()
                .expect("a well-formed identity validates");
            let encoded = serde_json::to_string(&receipt).expect("encodes");
            assert_eq!(
                serde_json::from_str::<EvalRunRootReceiptV2>(&encoded).expect("decodes"),
                receipt
            );
            assert!(encoded.contains(&format!("\"kind\":\"{}\"", identity.kind())));
        }

        // The closed vocabulary has no `unknown` arm, and an unknown kind is a
        // malformed frame rather than a silently accepted identity.
        let unknown =
            r#"{"run_dir_ref":"run-dir","disposition":"fresh","identity":{"kind":"plan9"}}"#;
        assert!(serde_json::from_str::<EvalRunRootReceiptV2>(unknown).is_err());
        // Neither does an unknown disposition.
        let unknown_disposition = r#"{"run_dir_ref":"run-dir","disposition":"maybe","identity":{"kind":"unix","device":1,"inode":2}}"#;
        assert!(serde_json::from_str::<EvalRunRootReceiptV2>(unknown_disposition).is_err());
        // An unknown field inside the receipt is refused.
        let unknown_field = r#"{"run_dir_ref":"run-dir","disposition":"fresh","identity":{"kind":"unix","device":1,"inode":2},"path":"/work"}"#;
        assert!(serde_json::from_str::<EvalRunRootReceiptV2>(unknown_field).is_err());
    }

    #[test]
    fn a_malformed_root_identity_is_refused() {
        // A Windows file index is a fixed-width 128-bit value; a shorter,
        // longer or non-lowercase-hex spelling names a different identity, so
        // it is refused rather than normalized.
        for file_id in [
            "0123456789abcdef0123456789abcde",
            "0123456789abcdef0123456789abcdef0",
            "0123456789ABCDEF0123456789abcdef",
            "0123456789abcdef0123456789abcdeg",
            "",
        ] {
            let receipt = EvalRunRootReceiptV2 {
                run_dir_ref: token("run-dir"),
                disposition: EvalRunRootDispositionV2::Fresh,
                identity: EvalRunRootIdentityV2::Windows {
                    volume_serial: 1,
                    file_id: file_id.to_owned(),
                },
            };
            assert!(
                matches!(
                    receipt.validate(),
                    Err(EvalRunSessionError::InvalidRootIdentity { kind: "windows" })
                ),
                "{file_id:?} must be refused"
            );
        }

        // The reference is validated like every other opaque reference. A
        // token is validated when it is minted, so an unsafe one can only
        // arrive by decoding; the receipt re-checks it rather than trusting the
        // decoder that let it through.
        let unsafe_ref: EvalRunTokenV2 =
            serde_json::from_str("\"bad\\u0001value\"").expect("a decodable token");
        let receipt = EvalRunRootReceiptV2 {
            run_dir_ref: unsafe_ref,
            disposition: EvalRunRootDispositionV2::Fresh,
            identity: EvalRunRootIdentityV2::Unix {
                device: 1,
                inode: 2,
            },
        };
        assert!(matches!(
            receipt.validate(),
            Err(EvalRunSessionError::InvalidPath { .. })
        ));
    }

    #[test]
    fn a_presenter_subtitle_is_refused_until_its_projection_is_proven() {
        let mut frame = planned();
        frame.presenter.subtitle = Some("swebench-verified · gpt-x".to_owned());
        assert!(matches!(
            frame.validate(),
            Err(EvalRunSessionError::UnprovenPresenterSubtitle)
        ));
        assert!(matches!(
            frame.encode(),
            Err(EvalRunSessionError::UnprovenPresenterSubtitle)
        ));
        // The profiles the parent needs are unaffected: only the unproven
        // free-text label is refused.
        frame.presenter.subtitle = None;
        frame.validate().expect("the omitted subtitle is admitted");
    }

    #[test]
    fn the_preparation_frames_round_trip_and_refuse_unknown_kinds() {
        let started = EvalRunSessionStartedV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunSessionKindV2::SessionStarted,
            session_id: SESSION.to_owned(),
            session_ordinal: 0,
            operation: EvalRunOperationV2::Run,
        };
        let encoded = started.encode().expect("encodes");
        assert_eq!(
            decode_eval_run_session_started(encoded.as_bytes()).expect("decodes"),
            started
        );

        // The session's first frame is ordinal 0 and nothing else.
        let mut late = started.clone();
        late.session_ordinal = 1;
        assert!(matches!(
            late.validate(),
            Err(EvalRunSessionError::SessionStartedOrdinal { ordinal: 1 })
        ));

        let phase = EvalRunPreparationPhaseV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunSessionKindV2::PreparationPhase,
            session_id: SESSION.to_owned(),
            session_ordinal: 1,
            phase: EvalRunPreparationPhaseKindV2::Sources,
            phase_revision: 0,
        };
        let encoded = phase.encode().expect("encodes");
        assert_eq!(
            decode_eval_run_preparation_phase(encoded.as_bytes()).expect("decodes"),
            phase
        );

        // One progress frame, held for the refusal cases below: they mutate a
        // frame of the kind they decode.
        let progress = EvalRunPreparationProgressV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunSessionKindV2::PreparationProgress,
            session_id: SESSION.to_owned(),
            session_ordinal: 2,
            phase: EvalRunPreparationPhaseKindV2::Sources,
            phase_revision: 0,
            revision: 1,
            counters: EvalRunPreparationCountersV2::Sources {
                completed: 3,
                total: Some(9),
            },
        };
        let progress_encoded = progress.encode().expect("encodes");

        for (counters, phase) in [
            (
                EvalRunPreparationCountersV2::Sources {
                    completed: 3,
                    total: Some(9),
                },
                EvalRunPreparationPhaseKindV2::Sources,
            ),
            (
                EvalRunPreparationCountersV2::Images {
                    prepared: 2,
                    reused: 1,
                    failed: 0,
                    total: None,
                },
                EvalRunPreparationPhaseKindV2::Images,
            ),
        ] {
            let progress = EvalRunPreparationProgressV2 {
                protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
                event: EvalRunSessionKindV2::PreparationProgress,
                session_id: SESSION.to_owned(),
                session_ordinal: 2,
                phase,
                phase_revision: 0,
                revision: 1,
                counters,
            };
            let encoded = progress.encode().expect("encodes");
            assert_eq!(
                decode_eval_run_preparation_progress(encoded.as_bytes()).expect("decodes"),
                progress
            );
        }

        // A kind the vocabulary does not carry is refused before the payload.
        let mut frame: Value = serde_json::from_str(&progress_encoded).expect("valid json");
        frame["event"] = json!("preparation_started");
        assert!(matches!(
            decode_eval_run_preparation_progress(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunSessionError::UnknownKind { .. })
        ));

        // An unknown field is refused.
        let mut frame: Value = serde_json::from_str(&progress_encoded).expect("valid json");
        frame["label"] = json!("sources");
        assert!(matches!(
            decode_eval_run_preparation_progress(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunSessionError::Malformed(_))
        ));

        // An unknown phase is refused.
        let mut frame: Value = serde_json::from_str(&progress_encoded).expect("valid json");
        frame["phase"] = json!("download");
        assert!(matches!(
            decode_eval_run_preparation_progress(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(EvalRunSessionError::Malformed(_))
        ));

        // The session frame bound is the shared observation frame bound, and it
        // counts the framing LF.
        let oversized =
            vec![b' '; crate::model::wire::eval_run::event::MAX_EVAL_RUN_EVENT_FRAME_BYTES + 1];
        assert!(matches!(
            decode_eval_run_session_started(&oversized),
            Err(EvalRunSessionError::Oversize { .. })
        ));
    }

    #[test]
    fn a_preparation_counter_scope_must_match_its_phase() {
        let progress = EvalRunPreparationProgressV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunSessionKindV2::PreparationProgress,
            session_id: SESSION.to_owned(),
            session_ordinal: 2,
            phase: EvalRunPreparationPhaseKindV2::Images,
            phase_revision: 0,
            revision: 1,
            counters: EvalRunPreparationCountersV2::Sources {
                completed: 1,
                total: None,
            },
        };
        assert!(matches!(
            progress.validate(),
            Err(EvalRunSessionError::PreparationScopePhaseMismatch {
                reported: "images",
                phase: "sources"
            })
        ));
    }

    #[test]
    fn a_preparation_total_below_completion_is_refused() {
        // A cumulative counter cannot report a total smaller than the work it
        // has already completed.
        for counters in [
            EvalRunPreparationCountersV2::Sources {
                completed: 5,
                total: Some(4),
            },
            EvalRunPreparationCountersV2::Images {
                prepared: 2,
                reused: 2,
                failed: 1,
                total: Some(4),
            },
        ] {
            assert!(matches!(
                counters.validate(),
                Err(EvalRunSessionError::PreparationTotalBelowCompletion { .. })
            ));
        }
        // An unknown total stays absent rather than becoming a fabricated zero,
        // and a total equal to completion is admitted.
        EvalRunPreparationCountersV2::Sources {
            completed: 5,
            total: None,
        }
        .validate()
        .expect("an unknown total is admitted");
        EvalRunPreparationCountersV2::Images {
            prepared: 2,
            reused: 2,
            failed: 1,
            total: Some(5),
        }
        .validate()
        .expect("a total equal to completion is admitted");
    }

    #[test]
    fn an_oversized_or_empty_reason_detail_is_refused() {
        let mut planned = planned();
        planned.capabilities.capabilities.insert(
            EvalRunCapabilityV2::FinalReport,
            EvalRunCapabilityStatusV2::Unavailable {
                reason: EvalRunTypedReasonV2 {
                    code: EvalRunReasonCodeV2::Other,
                    detail: Some(String::new()),
                },
            },
        );
        assert!(matches!(
            planned.validate(),
            Err(EvalRunSessionError::EmptyReasonDetail)
        ));
    }
}
