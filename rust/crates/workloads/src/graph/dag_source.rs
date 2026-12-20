// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One-pass parsing of the canonical agentic DAG JSONL source schema.
//!
//! This leaf parser validates one authored `dag_jsonl` source, preserving owned
//! exact JSON wires and normalizing FORK/SPAWN branch declarations, then hands
//! the validated program to [`crate::graph::input::compile_dag_jsonl_input`] for direct
//! graph lowering. It deliberately lives in the graph module — beside its sole
//! consumer — rather than in the linear dataset loader registry: `dag_jsonl` is a
//! graph source, never a linear `Dataset`, conversation, or credit-orchestrator
//! program.
//!
//! Source acquisition reuses the dataset module's registry-free
//! [`crate::dataset::huggingface::load_raw_documents`] seam, which frames a
//! line-delimited body wire-only instead of decoding a `Value` tree the loader
//! then discards; no [`crate::dataset::DatasetLoader`] registration or linear
//! composer is involved.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use crate::dataset::huggingface::load_raw_documents;
use crate::dataset::loader::RawDocument;
use crate::dataset::model::ConversationContextMode;
use crate::dataset::{DatasetError, DatasetSource, LoadConfig, Result, RowOrigin};
use aiperf_core::endpoints::extract_payload;
use aiperf_core::endpoints::models::ExtractedPayload;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::graph::model::{NoRequestSpec, ThinkTimeSpec};
use aiperf_core::model::graph::segment::{MessageRoleError, message_role};
use bytes::Bytes;
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value};

/// One validated `dag_jsonl` source before any linear-dataset composition.
///
/// Graph runtimes consume this owned program directly. It deliberately contains
/// no linear conversation, DAG-metadata, sampler, or session-manager state.
#[derive(Debug, Clone)]
pub struct DagJsonlProgram {
    /// Conversations in authored source order.
    pub conversations: Vec<DagJsonlConversation>,
}

/// One authored DAG conversation retained for direct graph lowering.
#[derive(Debug, Clone)]
pub struct DagJsonlConversation {
    /// Source coordinate used by validation diagnostics.
    pub origin: RowOrigin,
    /// Stable authored identifier.
    pub session_id: String,
    /// Turns in authored order.
    pub turns: Vec<DagJsonlTurn>,
    /// Fresh-context children dispatched before root turn zero.
    pub pre_session_spawns: Vec<String>,
    /// Authored per-conversation context mode; absent means the oracle's
    /// `dag_jsonl` default, `deltas_without_responses`.
    pub context_mode: Option<ConversationContextMode>,
}

/// One authored DAG turn with exact JSON object/array wires.
#[derive(Debug, Clone)]
pub struct DagJsonlTurn {
    /// Exact authored message-array wire.
    pub messages: Bytes,
    /// Optional per-turn model override.
    pub model: Option<String>,
    /// Optional endpoint-adapter name.
    pub endpoint: Option<String>,
    /// Optional streaming override.
    pub streaming: Option<bool>,
    /// Optional generation cap.
    pub max_tokens: Option<u32>,
    /// Exact optional tools-array wire.
    pub tools: Option<Bytes>,
    /// Exact optional vendor system-array wire.
    pub raw_system: Option<Bytes>,
    /// Exact optional extra-body object wire.
    pub extra: Option<Bytes>,
    /// Exact optional extra-header object wire.
    pub extra_headers: Option<Bytes>,
    /// Exact optional query-parameter object wire.
    pub request_parameters: Option<Bytes>,
    /// Request-free orchestrator semantics; inference turns carry `None`.
    pub no_request: Option<NoRequestSpec>,
    /// FORK descriptors attached after this turn.
    pub forks: Vec<DagJsonlFork>,
    /// SPAWN descriptors attached after this turn.
    pub spawns: Vec<DagJsonlSpawn>,
    /// Authored delay in milliseconds.
    pub delay_ms: f64,
    /// Authored position of this turn on the dataset's timeline, in
    /// milliseconds. Agentic replay places lanes by it and a profiling
    /// `fixed_schedule` floors each turn at it; every other graph run ignores
    /// it.
    pub timestamp_ms: Option<f64>,
    /// Whether any authored message in this turn carries the `system` role.
    ///
    /// Read once here, while the message array is already being parsed for
    /// shape validation, so the topology pass does not re-parse every turn's
    /// wire just to answer the same question.
    pub has_system: bool,
    /// Whether a `system` message sits after the first message of this turn's
    /// own array, read in the same parse as [`Self::has_system`].
    pub has_non_leading_system: bool,
}

/// One normalized FORK descriptor.
#[derive(Debug, Clone)]
pub struct DagJsonlFork {
    /// Child conversation identifier.
    pub child: String,
    /// Whether the parent may continue without joining the child.
    pub background: bool,
}

/// One normalized SPAWN group.
#[derive(Debug, Clone)]
pub struct DagJsonlSpawn {
    /// Fresh-context child conversation identifiers.
    pub children: Vec<String>,
    /// Optional parent turn index that waits for every child terminal.
    pub join_at: Option<usize>,
}

/// Parse and validate a `dag_jsonl` source exactly once for direct graph use.
pub async fn load_dag_jsonl_program(config: &LoadConfig) -> Result<DagJsonlProgram> {
    // A row is a graph vertex, not a sampling unit. Fetch and validate the
    // complete program before the graph layer applies any limit to root plans;
    // truncating here could silently delete a referenced child conversation.
    let mut complete = config.clone();
    complete.max_rows = None;
    if let DatasetSource::HuggingFace { max_rows, .. } = &mut complete.source {
        *max_rows = None;
    }
    let documents = load_raw_documents(&complete).await?;
    if documents.is_empty() {
        return Err(DatasetError::Validation(
            "DAG JSONL source contains no conversations".into(),
        ));
    }
    let mut ids = HashSet::new();
    let mut conversations = Vec::with_capacity(documents.len());
    for document in documents {
        // The document's authored bytes are the only source the parser reads;
        // the acquisition path deliberately carries no decoded `Value` tree.
        let RawDocument { wire, origin } = document;
        let parsed: DagConversationRaw<'_> = serde_json::from_slice(&wire).map_err(|error| {
            DatasetError::Validation(format!("{origin}: invalid DAG conversation: {error}"))
        })?;
        let has_system = parsed.validate(&origin)?;
        if !ids.insert(parsed.session_id.clone()) {
            return Err(DatasetError::DuplicateSession(parsed.session_id));
        }
        conversations.push(parsed.into_program(origin, has_system)?);
    }
    Ok(DagJsonlProgram { conversations })
}

/// Count authored non-tool input tokens and tool tokens for one direct DAG turn.
pub fn dag_jsonl_turn_token_counts(
    messages: &[u8],
    tools: Option<&[u8]>,
    tokenizer: &dyn TextTokenizer,
) -> Result<(Option<u64>, u64)> {
    let messages: Value = serde_json::from_slice(messages)?;
    let tools = tools.map(serde_json::from_slice).transpose()?;
    let mut payload = Map::new();
    payload.insert("messages".into(), messages);
    if let Some(tools) = tools {
        payload.insert("tools".into(), tools);
    }
    let extracted = extract_payload(&Value::Object(payload));
    let input_tokens = input_tokens_excluding_tools(&extracted, tokenizer)?;
    let tool_tokens = extracted
        .tool_texts
        .iter()
        .try_fold(0_u64, |count, text| add_token_count(count, text, tokenizer))?;
    Ok((input_tokens, tool_tokens))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DagConversationRaw<'a> {
    session_id: String,
    #[serde(default, borrow)]
    turns: Vec<DagTurnRaw<'a>>,
    #[serde(default)]
    pre_session_spawns: Vec<String>,
    #[serde(default)]
    context_mode: Option<ConversationContextMode>,
    #[serde(default)]
    orchestrator: bool,
    #[serde(default)]
    spawns: Vec<String>,
    #[serde(default)]
    rounds: Option<DagRoundsRaw>,
    #[serde(default)]
    think_time_ms: Option<f64>,
    #[serde(default)]
    think_time_sigma: Option<f64>,
    #[serde(default)]
    think_time_min_ms: Option<f64>,
    #[serde(default)]
    think_time_max_ms: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum DagRoundsRaw {
    Count(usize),
    PerRound(Vec<DagRoundRaw>),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DagRoundRaw {
    spawns: Vec<String>,
    #[serde(default)]
    think_time_ms: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DagTurnRaw<'a> {
    #[serde(borrow)]
    messages: &'a RawValue,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    endpoint: Option<String>,
    #[serde(default)]
    streaming: Option<bool>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default, borrow)]
    tools: Option<&'a RawValue>,
    #[serde(default, borrow)]
    raw_system: Option<&'a RawValue>,
    #[serde(default, borrow)]
    extra: Option<&'a RawValue>,
    #[serde(default, borrow)]
    extra_headers: Option<&'a RawValue>,
    #[serde(default, borrow)]
    request_parameters: Option<&'a RawValue>,
    #[serde(default)]
    forks: Vec<ForkEntry>,
    #[serde(default)]
    spawns: Vec<SpawnEntry>,
    #[serde(default)]
    delay: f64,
    #[serde(default)]
    timestamp: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum ForkEntry {
    Child(String),
    Config {
        child: String,
        #[serde(default)]
        background: bool,
    },
}

impl ForkEntry {
    fn child(&self) -> &str {
        match self {
            Self::Child(child) | Self::Config { child, .. } => child,
        }
    }

    fn background(&self) -> bool {
        matches!(
            self,
            Self::Config {
                background: true,
                ..
            }
        )
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum SpawnEntry {
    Child(String),
    Config {
        children: Vec<String>,
        #[serde(default)]
        join_at: Option<usize>,
    },
}

impl DagConversationRaw<'_> {
    /// Validate one authored conversation and return, per turn, whether that
    /// turn carries a `system` role message.
    fn validate(&self, origin: &impl std::fmt::Display) -> Result<Vec<SystemPlacement>> {
        if self.session_id.is_empty() {
            return Err(DatasetError::Validation(format!(
                "{origin}: DAG session_id must be non-empty"
            )));
        }
        if self.orchestrator {
            self.validate_orchestrator(origin)?;
            return Ok(Vec::new());
        }
        if self.turns.is_empty() {
            return Err(DatasetError::Validation(format!(
                "{origin}: DAG turns must be non-empty"
            )));
        }
        if !self.spawns.is_empty()
            || self.rounds.is_some()
            || self.think_time_ms.is_some()
            || self.think_time_sigma.is_some()
            || self.think_time_min_ms.is_some()
            || self.think_time_max_ms.is_some()
        {
            return Err(DatasetError::Validation(format!(
                "{origin}: conversation spawns, rounds, and think_time_* require orchestrator: true"
            )));
        }
        reject_duplicates(
            &self.pre_session_spawns,
            &format!("{origin}: pre_session_spawns"),
        )?;
        let mut has_system = Vec::with_capacity(self.turns.len());
        for (index, turn) in self.turns.iter().enumerate() {
            if turn.max_tokens == Some(0) {
                return Err(DatasetError::Validation(format!(
                    "{origin}: turn {index} max_tokens must be positive"
                )));
            }
            if !turn.delay.is_finite() || turn.delay < 0.0 {
                return Err(DatasetError::Validation(format!(
                    "{origin}: turn {index} delay must be finite and non-negative"
                )));
            }
            if turn
                .timestamp
                .is_some_and(|timestamp| !timestamp.is_finite() || timestamp < 0.0)
            {
                return Err(DatasetError::Validation(format!(
                    "{origin}: turn {index} timestamp must be finite and non-negative"
                )));
            }
            for (field, value) in [("model", &turn.model), ("endpoint", &turn.endpoint)] {
                if value.as_ref().is_some_and(|value| value.trim().is_empty()) {
                    return Err(DatasetError::Validation(format!(
                        "{origin}: turn {index} {field} must be non-empty when configured"
                    )));
                }
            }
            has_system.push(validate_messages(turn.messages, origin, index)?);
            validate_optional_array(turn.tools, "tools", origin, index)?;
            validate_optional_array(turn.raw_system, "raw_system", origin, index)?;
            validate_optional_object(turn.extra, "extra", origin, index)?;
            validate_optional_string_object(turn.extra_headers, "extra_headers", origin, index)?;
            validate_optional_string_object(
                turn.request_parameters,
                "request_parameters",
                origin,
                index,
            )?;
            let fork_children = turn
                .forks
                .iter()
                .map(|fork| fork.child().to_string())
                .collect::<Vec<_>>();
            reject_duplicates(&fork_children, &format!("{origin}: turn {index} forks"))?;
            for fork in &turn.forks {
                if fork.child().is_empty() {
                    return Err(DatasetError::Validation(format!(
                        "{origin}: turn {index} fork child cannot be empty"
                    )));
                }
            }
            let spawn_groups = spawn_groups(&turn.spawns)?;
            let mut all_spawn_children = Vec::new();
            for (children, join_at) in &spawn_groups {
                if children.is_empty() || children.iter().any(String::is_empty) {
                    return Err(DatasetError::Validation(format!(
                        "{origin}: turn {index} spawn children must be non-empty"
                    )));
                }
                reject_duplicates(children, &format!("{origin}: turn {index} spawn group"))?;
                if let Some(join_at) = join_at
                    && (*join_at <= index || *join_at >= self.turns.len())
                {
                    return Err(DatasetError::Validation(format!(
                        "{origin}: turn {index} spawn join_at={join_at} must be after the spawning turn and inside the conversation"
                    )));
                }
                all_spawn_children.extend(children.iter().cloned());
            }
            reject_duplicates(
                &all_spawn_children,
                &format!("{origin}: turn {index} spawn groups"),
            )?;
            if index + 1 < self.turns.len() && turn.forks.iter().any(|fork| !fork.background()) {
                return Err(DatasetError::Validation(format!(
                    "{origin}: turn {index} has a foreground fork before the terminal turn"
                )));
            }
        }
        Ok(has_system)
    }

    fn validate_orchestrator(&self, origin: &impl std::fmt::Display) -> Result<()> {
        let invalid = |message: &str| {
            Err(DatasetError::Validation(format!(
                "{origin}: invalid orchestrator: {message}"
            )))
        };
        if !self.turns.is_empty() {
            return invalid("orchestrator conversations must not author turns");
        }
        if !self.pre_session_spawns.is_empty() {
            return invalid("pre_session_spawns is not supported");
        }
        match &self.rounds {
            Some(DagRoundsRaw::Count(count)) => {
                if *count == 0 {
                    return invalid("rounds must be positive");
                }
                if self.spawns.is_empty() {
                    return invalid("integer rounds require conversation-level spawns");
                }
                reject_duplicates(&self.spawns, &format!("{origin}: spawns"))?;
            }
            Some(DagRoundsRaw::PerRound(rounds)) => {
                if rounds.is_empty() {
                    return invalid("rounds must be non-empty");
                }
                if !self.spawns.is_empty() {
                    return invalid("list rounds use per-round spawns, not conversation spawns");
                }
                let mut children = Vec::new();
                for (index, round) in rounds.iter().enumerate() {
                    if round.spawns.is_empty() || round.spawns.iter().any(String::is_empty) {
                        return invalid("each round must spawn non-empty child ids");
                    }
                    reject_duplicates(&round.spawns, &format!("{origin}: rounds[{index}].spawns"))?;
                    if round
                        .think_time_ms
                        .is_some_and(|value| !value.is_finite() || value < 0.0)
                    {
                        return invalid("round think_time_ms must be finite and non-negative");
                    }
                    children.extend(round.spawns.iter().cloned());
                }
                reject_duplicates(&children, &format!("{origin}: rounds"))?;
            }
            None => {
                if self.spawns.is_empty() {
                    return invalid(
                        "fire-and-forget orchestrators require conversation-level spawns",
                    );
                }
                if self.spawns.iter().any(String::is_empty) {
                    return invalid("spawn child ids must be non-empty");
                }
                reject_duplicates(&self.spawns, &format!("{origin}: spawns"))?;
            }
        }
        if self.spawns.iter().any(String::is_empty) {
            return invalid("spawn child ids must be non-empty");
        }
        if self.think_time_ms.is_some() && self.rounds.is_none() {
            return invalid("think_time_ms requires rounds");
        }
        if self
            .think_time_ms
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return invalid("think_time_ms must be finite and non-negative");
        }
        if self.think_time_sigma.is_some() && self.think_time_ms.is_none() {
            return invalid("think_time_sigma requires think_time_ms");
        }
        if self
            .think_time_sigma
            .is_some_and(|value| !value.is_finite() || value <= 0.0 || value > 10.0)
        {
            return invalid("think_time_sigma must be finite, positive, and at most 10");
        }
        if (self.think_time_min_ms.is_some() || self.think_time_max_ms.is_some())
            && self.think_time_sigma.is_none()
        {
            return invalid("think-time clamps require think_time_sigma");
        }
        for value in [self.think_time_min_ms, self.think_time_max_ms]
            .into_iter()
            .flatten()
        {
            if !value.is_finite() || value < 0.0 {
                return invalid("think-time clamps must be finite and non-negative");
            }
        }
        if self
            .think_time_min_ms
            .zip(self.think_time_max_ms)
            .is_some_and(|(min, max)| min > max)
        {
            return invalid("think_time_min_ms must not exceed think_time_max_ms");
        }
        Ok(())
    }

    fn think_time(&self, median_ms: f64) -> ThinkTimeSpec {
        ThinkTimeSpec {
            median_ms,
            sigma: self.think_time_sigma,
            min_ms: self.think_time_min_ms,
            max_ms: self.think_time_max_ms,
        }
    }

    fn orchestrator_turns(&self) -> Vec<DagJsonlTurn> {
        let rounds = match &self.rounds {
            Some(DagRoundsRaw::Count(count)) => (0..*count)
                .map(|_| (self.spawns.clone(), self.think_time_ms))
                .collect::<Vec<_>>(),
            Some(DagRoundsRaw::PerRound(rounds)) => rounds
                .iter()
                .map(|round| {
                    (
                        round.spawns.clone(),
                        round.think_time_ms.or(self.think_time_ms),
                    )
                })
                .collect(),
            None => Vec::new(),
        };
        if rounds.is_empty() {
            let spawns = if self.spawns.is_empty() {
                Vec::new()
            } else {
                vec![DagJsonlSpawn {
                    children: self.spawns.clone(),
                    join_at: None,
                }]
            };
            return vec![no_request_turn(
                NoRequestSpec {
                    think_time: None,
                    round_index: None,
                    is_graph_entry: true,
                    is_graph_terminal: false,
                },
                spawns,
            )];
        }
        let mut turns = rounds
            .into_iter()
            .enumerate()
            .map(|(round_index, (children, median_ms))| {
                no_request_turn(
                    NoRequestSpec {
                        think_time: median_ms.map(|median_ms| self.think_time(median_ms)),
                        round_index: Some(round_index),
                        is_graph_entry: round_index == 0,
                        is_graph_terminal: false,
                    },
                    vec![DagJsonlSpawn {
                        children,
                        join_at: Some(round_index + 1),
                    }],
                )
            })
            .collect::<Vec<_>>();
        turns.push(no_request_turn(
            NoRequestSpec {
                think_time: None,
                round_index: None,
                is_graph_entry: false,
                is_graph_terminal: true,
            },
            Vec::new(),
        ));
        turns
    }

    fn into_program(
        self,
        origin: RowOrigin,
        has_system: Vec<SystemPlacement>,
    ) -> Result<DagJsonlConversation> {
        if self.orchestrator {
            let turns = self.orchestrator_turns();
            return Ok(DagJsonlConversation {
                origin,
                session_id: self.session_id,
                turns,
                pre_session_spawns: Vec::new(),
                context_mode: self.context_mode,
            });
        }
        let turns = self
            .turns
            .into_iter()
            .zip(has_system)
            .map(|(turn, system)| {
                let spawns = spawn_groups(&turn.spawns)?
                    .into_iter()
                    .map(|(children, join_at)| DagJsonlSpawn { children, join_at })
                    .collect();
                Ok(DagJsonlTurn {
                    messages: Bytes::copy_from_slice(turn.messages.get().as_bytes()),
                    model: turn.model,
                    endpoint: turn.endpoint,
                    streaming: turn.streaming,
                    max_tokens: turn.max_tokens,
                    tools: turn
                        .tools
                        .map(|value| Bytes::copy_from_slice(value.get().as_bytes())),
                    raw_system: turn
                        .raw_system
                        .map(|value| Bytes::copy_from_slice(value.get().as_bytes())),
                    extra: turn
                        .extra
                        .map(|value| Bytes::copy_from_slice(value.get().as_bytes())),
                    extra_headers: turn
                        .extra_headers
                        .map(|value| Bytes::copy_from_slice(value.get().as_bytes())),
                    request_parameters: turn
                        .request_parameters
                        .map(|value| Bytes::copy_from_slice(value.get().as_bytes())),
                    no_request: None,
                    forks: turn
                        .forks
                        .into_iter()
                        .map(|fork| DagJsonlFork {
                            child: fork.child().to_string(),
                            background: fork.background(),
                        })
                        .collect(),
                    spawns,
                    delay_ms: turn.delay,
                    timestamp_ms: turn.timestamp,
                    has_system: system.any,
                    has_non_leading_system: system.after_first,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DagJsonlConversation {
            origin,
            session_id: self.session_id,
            turns,
            pre_session_spawns: self.pre_session_spawns,
            context_mode: self.context_mode,
        })
    }
}

fn no_request_turn(control: NoRequestSpec, spawns: Vec<DagJsonlSpawn>) -> DagJsonlTurn {
    DagJsonlTurn {
        messages: Bytes::new(),
        model: None,
        endpoint: None,
        streaming: None,
        max_tokens: None,
        tools: None,
        raw_system: None,
        extra: None,
        extra_headers: None,
        request_parameters: None,
        no_request: Some(control),
        forks: Vec::new(),
        spawns,
        delay_ms: 0.0,
        timestamp_ms: None,
        has_system: false,
        has_non_leading_system: false,
    }
}

fn spawn_groups(entries: &[SpawnEntry]) -> Result<Vec<(Vec<String>, Option<usize>)>> {
    let mut groups = Vec::new();
    let mut bare = Vec::new();
    for entry in entries {
        match entry {
            SpawnEntry::Child(child) => bare.push(child.clone()),
            SpawnEntry::Config { children, join_at } => {
                if !bare.is_empty() {
                    groups.push((std::mem::take(&mut bare), None));
                }
                groups.push((children.clone(), *join_at));
            }
        }
    }
    if !bare.is_empty() {
        groups.push((bare, None));
    }
    Ok(groups)
}

fn reject_duplicates(values: &[String], context: &str) -> Result<()> {
    let mut seen = HashSet::new();
    if let Some(value) = values.iter().find(|value| !seen.insert(value.as_str())) {
        return Err(DatasetError::Validation(format!(
            "{context}: duplicate child {value:?}"
        )));
    }
    Ok(())
}

/// Where a turn's authored `system` messages sit in its own message array.
#[derive(Clone, Copy)]
struct SystemPlacement {
    any: bool,
    after_first: bool,
}

fn validate_messages(
    raw: &RawValue,
    origin: &impl std::fmt::Display,
    turn: usize,
) -> Result<SystemPlacement> {
    // Borrow each message instead of materializing a `Value` tree for the whole
    // array: shape validation only needs the array framing and each message's
    // `role`, and the same walk answers the topology pass's `has_system`
    // question so no second parse of this wire is needed.
    let Ok(messages) = serde_json::from_str::<Vec<&RawValue>>(raw.get()) else {
        return Err(DatasetError::Validation(format!(
            "{origin}: turn {turn} messages must be an array"
        )));
    };
    let mut placement = SystemPlacement {
        any: false,
        after_first: false,
    };
    for (position, message) in messages.iter().enumerate() {
        match message_role(message.get()) {
            Ok(Some(role)) if role == "system" => {
                placement.any = true;
                placement.after_first |= position > 0;
            }
            Ok(Some(_)) => {}
            Ok(None) | Err(MessageRoleError::NotAnObject) => {
                return Err(DatasetError::Validation(format!(
                    "{origin}: turn {turn} messages must be non-empty objects with roles"
                )));
            }
            Err(MessageRoleError::Json(error)) => return Err(error.into()),
        }
    }
    if messages.is_empty() {
        return Err(DatasetError::Validation(format!(
            "{origin}: turn {turn} messages must be non-empty objects with roles"
        )));
    }
    Ok(placement)
}

fn validate_optional_array(
    raw: Option<&RawValue>,
    field: &str,
    origin: &impl std::fmt::Display,
    turn: usize,
) -> Result<()> {
    if let Some(raw) = raw
        && !wire_shape(raw)?.is_array()
    {
        return Err(DatasetError::Validation(format!(
            "{origin}: turn {turn} {field} must be an array"
        )));
    }
    Ok(())
}

fn validate_optional_object(
    raw: Option<&RawValue>,
    field: &str,
    origin: &impl std::fmt::Display,
    turn: usize,
) -> Result<()> {
    if let Some(raw) = raw
        && !wire_shape(raw)?.is_object()
    {
        return Err(DatasetError::Validation(format!(
            "{origin}: turn {turn} {field} must be an object"
        )));
    }
    Ok(())
}

fn validate_optional_string_object(
    raw: Option<&RawValue>,
    field: &str,
    origin: &impl std::fmt::Display,
    turn: usize,
) -> Result<()> {
    let Some(raw) = raw else { return Ok(()) };
    let shape = wire_shape(raw)?;
    if !shape.is_object() {
        return Err(DatasetError::Validation(format!(
            "{origin}: turn {turn} {field} must be an object"
        )));
    }
    if !shape.object_values_are_all_strings() {
        return Err(DatasetError::Validation(format!(
            "{origin}: turn {turn} {field} values must be strings"
        )));
    }
    Ok(())
}

/// The shape of one authored optional wire.
///
/// Optional-wire validation only asks what a wire *is* — an array, an object,
/// or an object whose values are all strings — never what it contains. The
/// borrowed [`RawValue`] already carries syntactically validated bytes, so the
/// answer is a shape, not a tree.
///
/// # Duplicate object keys
///
/// `serde_json`'s `Value` visitor inserts each entry into a [`Map`], so a
/// repeated key keeps its **last** value. This probe folds every entry instead,
/// so it classifies an object by *all* of its values. The two disagree only when
/// an earlier non-string value is followed by a later string for the same key
/// (`{"a":1,"a":"b"}`): `Value` accepts that object as all-strings, this probe
/// rejects it. That direction is stricter — it fails closed — and no legitimate
/// `dag_jsonl` wire repeats a key, so the divergence is deliberate rather than
/// emulated.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WireShape {
    Array,
    Object { all_values_are_strings: bool },
    String,
    Other,
}

impl WireShape {
    fn is_array(self) -> bool {
        self == Self::Array
    }

    fn is_object(self) -> bool {
        matches!(self, Self::Object { .. })
    }

    fn object_values_are_all_strings(self) -> bool {
        matches!(
            self,
            Self::Object {
                all_values_are_strings: true
            }
        )
    }
}

/// Classify one borrowed wire without materializing a `serde_json::Value` tree.
///
/// This walks the value through the deserializer instead of decoding it into
/// owned nodes, so it pays no per-node, per-key, or per-element allocation in
/// steady state; escaped strings and keys unescape into `serde_json`'s reusable
/// scratch buffer rather than into owned nodes. It still runs `serde_json`'s own
/// recursion-limit and number-range checks, so it accepts and rejects the same
/// documents the `Value` path did, with the single deliberate exception
/// documented on [`WireShape`] (duplicate object keys). The walk is recursive
/// for that reason: `IgnoredAny` would skip nested values through the
/// non-recursive raw scanner and silently drop both the depth limit and the
/// number-range check.
fn wire_shape(raw: &RawValue) -> Result<WireShape> {
    Ok(serde_json::from_str(raw.get())?)
}

impl<'de> Deserialize<'de> for WireShape {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(WireShapeVisitor)
    }
}

struct WireShapeVisitor;

/// `serde_json`'s own `Value` visitor re-interprets an object whose *first* key
/// is this token as the JSON text carried by that key's string value
/// (`serde_json::value::de`, `KeyClassifier`). The token is private to
/// `serde_json`, so it is spelled out here: the probe must classify a wire the
/// same way the `Value` tree the rest of the pipeline builds from the same bytes
/// does, or a wire accepted here could fail later in `extract_payload`.
///
/// Precondition: `serde_json`'s `arbitrary_precision` feature stays off. With it
/// on, `KeyClassifier` gains a sibling `"$serde_json::private::Number"` envelope
/// that retypes a wire through a decimal, and this probe would not mirror it —
/// reopening exactly the accept-where-the-`Value`-path-rejects gap this branch
/// closes. No workspace `Cargo.toml` enables that feature today; enabling it
/// would need the same treatment here.
const RAW_VALUE_TOKEN: &str = "$serde_json::private::RawValue";

/// Recognizes [`RAW_VALUE_TOKEN`] without materializing the key.
///
/// `Cow<'de, str>` cannot be used for this: serde's blanket `Cow` impl always
/// routes through `String`, which would allocate for every object key and give
/// back the allocation win this probe exists for. `MapKey` hands an unescaped
/// key to `visit_borrowed_str`, so a comparison-only visitor stays allocation
/// free for ordinary wires.
struct IsRawValueToken;

impl<'de> serde::de::DeserializeSeed<'de> for IsRawValueToken {
    type Value = bool;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<bool, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_str(self)
    }
}

impl<'de> serde::de::Visitor<'de> for IsRawValueToken {
    type Value = bool;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a string key")
    }

    fn visit_str<E>(self, value: &str) -> std::result::Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(value == RAW_VALUE_TOKEN)
    }

    fn visit_borrowed_str<E>(self, value: &'de str) -> std::result::Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(value == RAW_VALUE_TOKEN)
    }
}

impl<'de> serde::de::Visitor<'de> for WireShapeVisitor {
    type Value = WireShape;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("any JSON value")
    }

    fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<WireShape, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        while sequence.next_element::<WireShape>()?.is_some() {}
        Ok(WireShape::Array)
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<WireShape, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        // Only the first key can open serde_json's raw-value envelope; every
        // later key is an ordinary key, so it is skipped without materializing.
        let Some(is_raw_value) = map.next_key_seed(IsRawValueToken)? else {
            return Ok(WireShape::Object {
                all_values_are_strings: true,
            });
        };
        if is_raw_value {
            // Mirror `Value`: the envelope's string value is itself JSON, and
            // that decoded value is the wire's real shape. `Cow` allocating
            // here is irrelevant — no legitimate wire reaches this branch.
            //
            // Both paths reject a non-string envelope value; only the rendered
            // noun differs (`Value` says "expected raw value", this says
            // "expected a string"). That is a malformed-input diagnostic, not an
            // acceptance difference.
            let inner: Cow<'de, str> = map.next_value()?;
            return serde_json::from_str(&inner).map_err(serde::de::Error::custom);
        }
        let mut all_values_are_strings = map.next_value::<WireShape>()? == WireShape::String;
        while let Some((_key, value)) = map.next_entry::<serde::de::IgnoredAny, WireShape>()? {
            all_values_are_strings &= value == WireShape::String;
        }
        Ok(WireShape::Object {
            all_values_are_strings,
        })
    }

    fn visit_bool<E>(self, _value: bool) -> std::result::Result<WireShape, E> {
        Ok(WireShape::Other)
    }

    fn visit_i64<E>(self, _value: i64) -> std::result::Result<WireShape, E> {
        Ok(WireShape::Other)
    }

    fn visit_u64<E>(self, _value: u64) -> std::result::Result<WireShape, E> {
        Ok(WireShape::Other)
    }

    fn visit_f64<E>(self, _value: f64) -> std::result::Result<WireShape, E> {
        Ok(WireShape::Other)
    }

    fn visit_str<E>(self, _value: &str) -> std::result::Result<WireShape, E> {
        Ok(WireShape::String)
    }

    fn visit_borrowed_str<E>(self, _value: &'de str) -> std::result::Result<WireShape, E> {
        Ok(WireShape::String)
    }

    fn visit_string<E>(self, _value: String) -> std::result::Result<WireShape, E> {
        Ok(WireShape::String)
    }

    fn visit_unit<E>(self) -> std::result::Result<WireShape, E> {
        Ok(WireShape::Other)
    }
}

fn input_tokens_excluding_tools(
    extracted: &ExtractedPayload,
    tokenizer: &dyn TextTokenizer,
) -> Result<Option<u64>> {
    let mut excluded = HashMap::<&str, usize>::new();
    for text in &extracted.tool_texts {
        *excluded.entry(text).or_default() += 1;
    }
    let mut count =
        (extracted.pretokenised_token_count > 0).then_some(extracted.pretokenised_token_count);
    for text in &extracted.texts {
        if let Some(remaining) = excluded.get_mut(text.as_str())
            && *remaining > 0
        {
            *remaining -= 1;
            continue;
        }
        // The zero seed is an addition identity only after actual text exists.
        count = Some(add_token_count(count.unwrap_or_default(), text, tokenizer)?);
    }
    Ok(count)
}

fn add_token_count(count: u64, text: &str, tokenizer: &dyn TextTokenizer) -> Result<u64> {
    count
        .checked_add(tokenizer.count(text)? as u64)
        .ok_or_else(|| DatasetError::Validation("DAG token count overflowed u64".into()))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    async fn program(value: Value) -> Result<DagJsonlProgram> {
        load_dag_jsonl_program(&LoadConfig::new(DatasetSource::Inline(value))).await
    }

    /// A JSONL byte source acquires wire-only documents, and must lower exactly
    /// the program the inline source does: same conversations, turns, and
    /// authored message bytes.
    #[tokio::test]
    async fn jsonl_byte_source_lowers_the_same_program_as_inline() {
        let conversations = json!([
            {"session_id":"root","turns":[{"messages":[{"role":"user","content":"q"}]}]},
            {"session_id":"child","turns":[{"messages":[{"role":"user","content":"c"}]}]}
        ]);
        let mut body = conversations
            .as_array()
            .expect("fixture is an array")
            .iter()
            .map(|conversation| serde_json::to_vec(conversation).unwrap())
            .collect::<Vec<_>>()
            .join(&b'\n');
        body.push(b'\n');

        let from_bytes =
            load_dag_jsonl_program(&LoadConfig::new(DatasetSource::Bytes(Bytes::from(body))))
                .await
                .unwrap();
        let from_inline = program(conversations).await.unwrap();
        assert_eq!(
            from_bytes.conversations.len(),
            from_inline.conversations.len()
        );
        for (bytes, inline) in from_bytes
            .conversations
            .iter()
            .zip(&from_inline.conversations)
        {
            assert_eq!(bytes.session_id, inline.session_id);
            assert_eq!(bytes.turns.len(), inline.turns.len());
            for (bytes_turn, inline_turn) in bytes.turns.iter().zip(&inline.turns) {
                assert_eq!(bytes_turn.messages, inline_turn.messages);
                assert_eq!(bytes_turn.delay_ms, inline_turn.delay_ms);
            }
        }
    }

    /// The wire-only acquisition keeps the line-numbered diagnostic for a
    /// malformed record instead of collapsing it into a typed-parse error.
    #[tokio::test]
    async fn jsonl_byte_source_reports_the_malformed_line() {
        let body = Bytes::from_static(
            b"{\"session_id\":\"root\",\"turns\":[{\"messages\":[{\"role\":\"user\",\"content\":\"q\"}]}]}\n{\"session_id\":",
        );
        let error = load_dag_jsonl_program(&LoadConfig::new(DatasetSource::Bytes(body)))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("invalid JSON"), "{error}");
    }

    #[test]
    fn borrowed_wire_shape_pins_the_value_recursion_boundary() {
        for (open, close) in [("[", "]"), ("{\"child\":", "}")] {
            for (depth, accepted) in [(127, true), (128, false)] {
                let wire = format!("{}null{}", open.repeat(depth), close.repeat(depth));
                assert_eq!(
                    serde_json::from_str::<Value>(&wire).is_ok(),
                    accepted,
                    "Value recursion boundary at depth {depth} for {open}"
                );
                assert_eq!(
                    wire_shape(&raw_wire(&wire)).is_ok(),
                    accepted,
                    "borrowed probe recursion boundary at depth {depth} for {open}"
                );
            }
        }
    }

    /// The borrowed shape probe must accept and reject exactly what
    /// materializing a `serde_json::Value` accepted and rejected, including the
    /// two rejections that come from `Value`'s own limits rather than from the
    /// DAG grammar (the nesting-depth limit and the number-range check) and
    /// `Value`'s raw-value envelope key. Duplicate object keys are the one
    /// deliberate exception; [`duplicate_object_keys_are_stricter_than_the_value_oracle`]
    /// pins it.
    #[test]
    fn borrowed_wire_shape_matches_the_value_oracle() {
        let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
        let shallow = format!("{}{}", "[".repeat(8), "]".repeat(8));
        let cases = [
            "[]",
            "[1,2]",
            r#"[{"a":1}]"#,
            "{}",
            r#"{"a":"b"}"#,
            r#"{"a":1}"#,
            r#"{"a":"b","c":"d"}"#,
            r#"{"a":{"b":["c",{"d":null}]}}"#,
            "null",
            "true",
            "0",
            "-1",
            "1.5",
            r#""text""#,
            "[1e400]",
            r#"{"a":1e400}"#,
            "[1e308]",
            &shallow,
            &deep,
            // `Value` re-parses the string value of an object whose first key is
            // serde_json's raw-value token, so the wire's shape is the decoded
            // text, not an object.
            r#"{"$serde_json::private::RawValue":"1"}"#,
            r#"{"$serde_json::private::RawValue":"[]"}"#,
            r#"{"$serde_json::private::RawValue":"{}"}"#,
            r#"{"$serde_json::private::RawValue":"\"text\""}"#,
            // Non-string envelope values must be rejected by both visitors.
            r#"{"$serde_json::private::RawValue":1}"#,
            r#"{"$serde_json::private::RawValue":true}"#,
            r#"{"$serde_json::private::RawValue":null}"#,
            r#"{"$serde_json::private::RawValue":[]}"#,
            r#"{"$serde_json::private::RawValue":{}}"#,
            // Executably pin arbitrary_precision being disabled in the actual
            // resolved feature graph: enabling it retypes this object in Value
            // and bare numbers in the probe, breaking these shape assertions.
            r#"{"$serde_json::private::Number":"1"}"#,
            r#"{"$serde_json::private::Number":1}"#,
            // The token only opens the envelope as the *first* key.
            r#"{"a":1,"$serde_json::private::RawValue":"[]"}"#,
            // An envelope followed by another entry leaves trailing content.
            r#"{"$serde_json::private::RawValue":"1","b":2}"#,
        ];
        for wire in cases {
            let oracle = serde_json::from_str::<Value>(wire);
            let probe = wire_shape(&raw_wire(wire));
            assert_eq!(
                oracle.is_ok(),
                probe.is_ok(),
                "{wire}: Value and the borrowed probe disagree on acceptance"
            );
            let (Ok(value), Ok(shape)) = (&oracle, &probe) else {
                continue;
            };
            assert_eq!(value.is_array(), shape.is_array(), "{wire}");
            assert_eq!(value.is_object(), shape.is_object(), "{wire}");
            assert_eq!(
                value.is_string(),
                *shape == WireShape::String,
                "{wire}: string classification"
            );
            // Only an object has a "values are all strings" answer; a non-object
            // has none on either side.
            assert_eq!(
                value
                    .as_object()
                    .map(|object| object.values().all(Value::is_string)),
                match shape {
                    WireShape::Object {
                        all_values_are_strings,
                    } => Some(*all_values_are_strings),
                    _ => None,
                },
                "{wire}: string-valued object classification"
            );
        }
    }

    /// Duplicate object keys are the one wire class where the borrowed probe is
    /// deliberately stricter than the `Value` oracle. `Value` inserts into a
    /// `Map`, so a repeated key keeps its last value; the probe folds every
    /// entry. The probe therefore rejects an object whose earlier non-string
    /// value is rescued by a later string for the same key — the fail-closed
    /// direction — and agrees everywhere else.
    #[test]
    fn duplicate_object_keys_are_stricter_than_the_value_oracle() {
        const ORIGIN: &str = "row 1";
        for (wire, value_answer, probe_answer) in [
            // Last value wins in `Value`, so this object is all-strings there.
            (r#"{"a":1,"a":"b"}"#, true, false),
            // The last value is a number, so both reject.
            (r#"{"a":"b","a":1}"#, false, false),
            (r#"{"a":"b","a":"c"}"#, true, true),
            (r#"{"a":1,"a":2}"#, false, false),
        ] {
            let value = serde_json::from_str::<Value>(wire).expect("wire is valid JSON");
            assert_eq!(
                value
                    .as_object()
                    .map(|object| object.values().all(Value::is_string))
                    .expect("case is an object"),
                value_answer,
                "{wire}: Value oracle"
            );
            let shape = wire_shape(&raw_wire(wire)).expect("wire is valid JSON");
            assert_eq!(
                shape.object_values_are_all_strings(),
                probe_answer,
                "{wire}: borrowed probe"
            );
        }

        // The stricter answer reaches the validator as a rejection.
        let wire = raw_wire(r#"{"a":1,"a":"b"}"#);
        assert_eq!(
            validate_optional_string_object(Some(&wire), "extra_headers", &ORIGIN, 0)
                .unwrap_err()
                .to_string(),
            format!("invalid dataset: {ORIGIN}: turn 0 extra_headers values must be strings")
        );
    }

    /// The two rejections that come from `serde_json`'s own limits — not from
    /// the DAG grammar — reach all three validators with the exact message the
    /// `Value` path rendered, so a caller sees no diagnostic change.
    #[test]
    fn optional_wire_limits_keep_the_value_path_messages() {
        const ORIGIN: &str = "row 1";
        let deep_array = format!("{}{}", "[".repeat(200), "]".repeat(200));
        let deep_object = format!("{{\"a\":{deep_array}}}");
        let value_message = |wire: &str| {
            DatasetError::Json(
                serde_json::from_str::<Value>(wire).expect_err("the Value path rejects"),
            )
            .to_string()
        };

        for wire in [deep_array.as_str(), "[1e400]"] {
            let raw = raw_wire(wire);
            assert_eq!(
                validate_optional_array(Some(&raw), "tools", &ORIGIN, 0)
                    .expect_err("the probe rejects")
                    .to_string(),
                value_message(wire),
                "{wire}: tools"
            );
        }

        for wire in [deep_object.as_str(), r#"{"a":1e400}"#] {
            let raw = raw_wire(wire);
            assert_eq!(
                validate_optional_object(Some(&raw), "extra", &ORIGIN, 0)
                    .expect_err("the probe rejects")
                    .to_string(),
                value_message(wire),
                "{wire}: extra"
            );
            // The same two limits must survive the validator whose body changed
            // shape the most: it classifies, then checks object-ness, then
            // string-valuedness, and must still fail on the JSON error first.
            assert_eq!(
                validate_optional_string_object(Some(&raw), "extra_headers", &ORIGIN, 0)
                    .expect_err("the probe rejects")
                    .to_string(),
                value_message(wire),
                "{wire}: extra_headers"
            );
        }
    }

    /// The borrowed probe enforces the same grammar, error precedence, and
    /// diagnostics as the `Value` path.
    #[test]
    fn optional_wire_validation_keeps_the_value_path_diagnostics() {
        const ORIGIN: &str = "row 1";
        // `DatasetError::Validation` renders with its own prefix.
        let message = |detail: String| format!("invalid dataset: {detail}");

        for (wire, accepted) in [
            ("[]", true),
            ("[1,2]", true),
            (r#"[{"a":1}]"#, true),
            ("{}", false),
            (r#"{"a":1}"#, false),
            ("null", false),
            (r#""text""#, false),
            ("1", false),
        ] {
            let wire = raw_wire(wire);
            let result = validate_optional_array(Some(&wire), "tools", &ORIGIN, 0);
            assert_eq!(result.is_ok(), accepted, "tools={wire:?}");
            if !accepted {
                assert_eq!(
                    result.unwrap_err().to_string(),
                    message(format!("{ORIGIN}: turn 0 tools must be an array"))
                );
            }
        }

        for (wire, accepted) in [
            ("{}", true),
            (r#"{"a":1}"#, true),
            (r#"{"a":{"b":1}}"#, true),
            ("[]", false),
            ("null", false),
            (r#""text""#, false),
        ] {
            let wire = raw_wire(wire);
            let result = validate_optional_object(Some(&wire), "extra", &ORIGIN, 0);
            assert_eq!(result.is_ok(), accepted, "extra={wire:?}");
            if !accepted {
                assert_eq!(
                    result.unwrap_err().to_string(),
                    message(format!("{ORIGIN}: turn 0 extra must be an object"))
                );
            }
        }

        for (wire, error) in [
            ("{}", None),
            (r#"{"a":"b"}"#, None),
            (r#"{"a":"b","c":"d"}"#, None),
            (
                "[]",
                Some(message(format!(
                    "{ORIGIN}: turn 0 extra_headers must be an object"
                ))),
            ),
            (
                "null",
                Some(message(format!(
                    "{ORIGIN}: turn 0 extra_headers must be an object"
                ))),
            ),
            (
                r#"{"a":"b","c":1}"#,
                Some(message(format!(
                    "{ORIGIN}: turn 0 extra_headers values must be strings"
                ))),
            ),
            (
                r#"{"a":null}"#,
                Some(message(format!(
                    "{ORIGIN}: turn 0 extra_headers values must be strings"
                ))),
            ),
        ] {
            let wire = raw_wire(wire);
            let result = validate_optional_string_object(Some(&wire), "extra_headers", &ORIGIN, 0);
            match error {
                None => assert!(result.is_ok(), "extra_headers={wire:?}"),
                Some(expected) => assert_eq!(result.unwrap_err().to_string(), expected),
            }
        }
    }

    fn raw_wire(wire: &str) -> Box<RawValue> {
        RawValue::from_string(wire.to_string()).expect("test wire is syntactically valid JSON")
    }

    #[test]
    fn textless_dag_turn_has_no_authored_input_measurement() {
        let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
        let messages = serde_json::to_vec(&json!([{
            "role": "user", "content": [{
                "type": "input_image", "image_url": "https://example.invalid/image.png"
            }]
        }]))
        .unwrap();
        assert_eq!(
            dag_jsonl_turn_token_counts(&messages, None, &tokenizer).unwrap(),
            (None, 0)
        );
        let text = serde_json::to_vec(&json!([{"role": "user", "content": "hello"}])).unwrap();
        assert_eq!(
            dag_jsonl_turn_token_counts(&text, None, &tokenizer).unwrap(),
            (Some(1), 0)
        );
    }

    #[tokio::test]
    async fn parser_normalizes_forks_spawns_and_exact_turn_wires() {
        let parsed = program(json!([
            {
                "session_id":"root",
                "pre_session_spawns":["pre"],
                "turns":[{
                    "messages":[{"role":"user","content":"q"}],
                    "forks":[{"child":"fork","background":true}],
                    "spawns":[{"children":["spawn"],"join_at":1}]
                }, {"messages":[{"role":"user","content":"joined"}]}]
            },
            {"session_id":"fork","turns":[{"messages":[{"role":"user","content":"f"}]}]},
            {"session_id":"spawn","turns":[{"messages":[{"role":"user","content":"s"}]}]},
            {"session_id":"pre","turns":[{"messages":[{"role":"user","content":"p"}]}]}
        ]))
        .await
        .unwrap();
        let root = &parsed.conversations[0];
        assert_eq!(root.session_id, "root");
        assert_eq!(root.pre_session_spawns, ["pre"]);
        assert_eq!(root.turns[0].forks[0].child, "fork");
        assert!(root.turns[0].forks[0].background);
        assert_eq!(root.turns[0].spawns[0].children, ["spawn"]);
        assert_eq!(root.turns[0].spawns[0].join_at, Some(1));
        let messages: Value = serde_json::from_slice(&root.turns[0].messages).unwrap();
        assert_eq!(messages[0]["content"], "q");
    }

    #[tokio::test]
    async fn turn_timestamps_are_optional_finite_non_negative_milliseconds() {
        let parsed = program(json!([{
            "session_id":"root",
            "turns":[
                {"messages":[{"role":"user","content":"a"}],"timestamp":0},
                {"messages":[{"role":"user","content":"b"}],"timestamp":1500.5},
                {"messages":[{"role":"user","content":"c"}]}
            ]
        }]))
        .await
        .unwrap();
        let stamps: Vec<_> = parsed.conversations[0]
            .turns
            .iter()
            .map(|turn| turn.timestamp_ms)
            .collect();
        assert_eq!(stamps, [Some(0.0), Some(1500.5), None]);

        for (timestamp, expected) in [
            (json!(-1), "timestamp must be finite and non-negative"),
            (json!("10"), "invalid DAG conversation"),
        ] {
            let error = program(json!([{
                "session_id":"root",
                "turns":[{"messages":[{"role":"user","content":"a"}],"timestamp":timestamp}]
            }]))
            .await
            .expect_err("invalid timestamp must fail closed")
            .to_string();
            assert!(error.contains(expected), "{timestamp}: {error}");
        }
    }

    #[tokio::test]
    async fn empty_and_locally_malformed_sources_fail_in_the_parser() {
        assert!(program(json!([])).await.is_err());
        assert!(
            program(json!([{"session_id":"x","turns":[{"messages":[]}]}]))
                .await
                .is_err()
        );
        assert!(
            program(json!([{
                "session_id":"x",
                "turns":[{"messages":[{"role":"user"}],"spawns":["a","a"]}]
            }]))
            .await
            .is_err()
        );
    }

    #[tokio::test]
    async fn row_cap_never_hides_an_invalid_dag_vertex() {
        let mut config = LoadConfig::new(DatasetSource::Inline(json!([
            {"session_id":"root","turns":[{"messages":[{"role":"user"}]}]},
            {"session_id":"hidden-by-a-row-cap","turns":[{"messages":[]}]}
        ])));
        config.max_rows = Some(1);
        assert!(load_dag_jsonl_program(&config).await.is_err());
    }

    #[tokio::test]
    async fn integer_round_orchestrator_synthesizes_spawns_joins_and_terminal_gate() {
        let parsed = program(json!([{
            "session_id":"root",
            "orchestrator":true,
            "rounds":2,
            "spawns":["left","right"],
            "think_time_ms":125.0,
            "think_time_sigma":0.5,
            "think_time_min_ms":10.0,
            "think_time_max_ms":500.0
        }]))
        .await
        .unwrap();
        let turns = &parsed.conversations[0].turns;
        assert_eq!(turns.len(), 3);
        for (round, turn) in turns.iter().enumerate().take(2) {
            assert!(turn.messages.is_empty());
            assert!(turn.model.is_none());
            assert_eq!(turn.spawns.len(), 1);
            assert_eq!(turn.spawns[0].children, ["left", "right"]);
            assert_eq!(turn.spawns[0].join_at, Some(round + 1));
            assert_eq!(
                turn.no_request,
                Some(NoRequestSpec {
                    think_time: Some(ThinkTimeSpec {
                        median_ms: 125.0,
                        sigma: Some(0.5),
                        min_ms: Some(10.0),
                        max_ms: Some(500.0),
                    }),
                    round_index: Some(round),
                    is_graph_entry: round == 0,
                    is_graph_terminal: false,
                })
            );
        }
        assert!(turns[2].spawns.is_empty());
        assert_eq!(
            turns[2].no_request,
            Some(NoRequestSpec {
                think_time: None,
                round_index: None,
                is_graph_entry: false,
                is_graph_terminal: true,
            })
        );
    }

    #[tokio::test]
    async fn list_rounds_keep_distinct_children_and_per_round_think_medians() {
        let parsed = program(json!([{
            "session_id":"root",
            "orchestrator":true,
            "think_time_ms":20.0,
            "rounds":[
                {"spawns":["r0-left","r0-right"],"think_time_ms":5.0},
                {"spawns":["r1-left"]}
            ]
        }]))
        .await
        .unwrap();
        let turns = &parsed.conversations[0].turns;
        assert_eq!(turns.len(), 3);
        assert_eq!(turns[0].spawns[0].children, ["r0-left", "r0-right"]);
        assert_eq!(turns[1].spawns[0].children, ["r1-left"]);
        assert_eq!(
            turns[0]
                .no_request
                .and_then(|control| control.think_time)
                .map(|spec| spec.median_ms),
            Some(5.0)
        );
        assert_eq!(
            turns[1]
                .no_request
                .and_then(|control| control.think_time)
                .map(|spec| spec.median_ms),
            Some(20.0)
        );
        assert_eq!(turns[0].spawns[0].join_at, Some(1));
        assert_eq!(turns[1].spawns[0].join_at, Some(2));
    }

    #[tokio::test]
    async fn fire_and_forget_orchestrator_has_entry_but_no_terminal_gate() {
        let parsed = program(json!([{
            "session_id":"root",
            "orchestrator":true,
            "spawns":["child"]
        }]))
        .await
        .unwrap();
        let turns = &parsed.conversations[0].turns;
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].spawns[0].children, ["child"]);
        assert_eq!(turns[0].spawns[0].join_at, None);
        assert_eq!(
            turns[0].no_request,
            Some(NoRequestSpec {
                think_time: None,
                round_index: None,
                is_graph_entry: true,
                is_graph_terminal: false,
            })
        );
    }

    #[tokio::test]
    async fn malformed_orchestrator_shapes_fail_closed() {
        for (conversation, expected) in [
            (
                json!({"session_id":"root","orchestrator":true}),
                "require conversation-level spawns",
            ),
            (
                json!({"session_id":"root","orchestrator":true,"rounds":0,"spawns":["child"]}),
                "rounds must be positive",
            ),
            (
                json!({"session_id":"root","orchestrator":true,"rounds":[],"spawns":["child"]}),
                "rounds must be non-empty",
            ),
            (
                json!({"session_id":"root","orchestrator":true,"spawns":["child"],"turns":[{"messages":[{"role":"user","content":"authored"}]}]}),
                "must not author turns",
            ),
            (
                json!({"session_id":"root","orchestrator":true,"spawns":["child"],"think_time_ms":1.0}),
                "think_time_ms requires rounds",
            ),
            (
                json!({"session_id":"root","orchestrator":true,"rounds":1,"spawns":["child"],"think_time_ms":1.0,"think_time_min_ms":0.0}),
                "clamps require think_time_sigma",
            ),
            (
                json!({"session_id":"root","orchestrator":true,"rounds":[{"spawns":["same"]},{"spawns":["same"]}]}),
                "duplicate",
            ),
        ] {
            let error = program(json!([conversation]))
                .await
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{error}; expected {expected:?}");
        }
        let error = program(json!([{
            "session_id":"root",
            "turns":[{"messages":[{"role":"user","content":"q"}]}],
            "spawns":["child"]
        }]))
        .await
        .unwrap_err()
        .to_string();
        assert!(error.contains("require orchestrator: true"), "{error}");
    }

    #[tokio::test]
    async fn conversation_context_mode_is_parsed_for_the_executing_route() {
        let parsed = program(json!([{
            "session_id":"root",
            "turns":[{"messages":[{"role":"user","content":"q"}]}],
            "context_mode":"message_array_with_responses"
        }]))
        .await
        .unwrap();
        assert_eq!(
            parsed.conversations[0].context_mode,
            Some(ConversationContextMode::MessageArrayWithResponses)
        );
        assert!(
            program(json!([{
                "session_id":"root",
                "turns":[{"messages":[{"role":"user","content":"q"}]}],
                "context_mode":"bogus"
            }]))
            .await
            .is_err()
        );
    }

    #[tokio::test]
    async fn genuinely_unknown_conversation_keys_keep_the_generic_error() {
        let error = program(json!([{
            "session_id":"root",
            "turns":[{"messages":[{"role":"user","content":"q"}]}],
            "bogus":true
        }]))
        .await
        .unwrap_err();
        let message = error.to_string();
        assert!(message.contains("unknown field"), "{message}");
        assert!(!message.contains("orchestrator-spine"), "{message}");
    }
}
