// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored conditional-graph document model and strict YAML/JSON decode.
//!
//! The authored format is a pre-IR surface: a `graph` block (state channels,
//! LLM and replay nodes, static and conditional edges) plus a `traces` block
//! (per-trace pinned branches, recorded replay outputs, and initial channel
//! state). It is decoded strictly — a raw layer with `deny_unknown_fields`
//! rejects typos, then an explicit conversion enforces per-node-kind field rules
//! that serde cannot express on a tagged enum. Nothing here executes; the
//! compiler in the parent module resolves, prunes, and folds each trace into the
//! flat graph.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt::{self, Display};
use std::marker::PhantomData;

use serde::Deserialize;
use serde::de::{self, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::Value;

use aiperf_core::model::graph::model::{
    ChannelRequirement, ChannelType, Count, ReducerName, reserved_executor_metadata_key,
};
use aiperf_core::model::graph::timing::{
    TimingRangeError, validate_microseconds, validate_milliseconds, validate_seconds,
};

/// Focused authored-graph parse or lowering failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConditionalError(pub String);

impl ConditionalError {
    pub fn message(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl Display for ConditionalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for ConditionalError {}

impl From<serde_json::Error> for ConditionalError {
    fn from(error: serde_json::Error) -> Self {
        Self::message(error.to_string())
    }
}

impl From<serde_yaml::Error> for ConditionalError {
    fn from(error: serde_yaml::Error) -> Self {
        Self::message(error.to_string())
    }
}

// ---------------------------------------------------------------------------
// Clean model (the compiler consumes these)
// ---------------------------------------------------------------------------

/// A decoded authored conditional-graph document.
#[derive(Debug, Clone, PartialEq)]
pub struct AuthoredGraphDoc {
    pub graph: AuthoredGraph,
    pub traces: Vec<AuthoredTrace>,
}

/// The authored graph topology, shared by every trace before resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct AuthoredGraph {
    pub state: BTreeMap<String, AuthoredChannelSpec>,
    pub nodes: BTreeMap<String, AuthoredNode>,
    pub edges: Vec<AuthoredEdge>,
}

/// A state-channel declaration. Typed authored kinds (`json`/`image`) collapse
/// to the flat core's `text`/`messages` — no runtime type is preserved.
#[derive(Debug, Clone, PartialEq)]
pub struct AuthoredChannelSpec {
    pub channel_type: ChannelType,
    pub reducer: ReducerName,
}

/// An authored node: a dispatching LLM node or a non-dispatching replay node.
#[derive(Debug, Clone, PartialEq)]
pub enum AuthoredNode {
    Llm(AuthoredLlmNode),
    Replay(AuthoredReplayNode),
}

/// A dispatching LLM node.
#[derive(Debug, Clone, PartialEq)]
pub struct AuthoredLlmNode {
    pub prompt: Vec<PromptGrammarItem>,
    pub output: String,
    pub inputs: Vec<ChannelRequirement>,
    pub streaming: bool,
    pub endpoint: Option<String>,
    pub max_tokens: Option<usize>,
    pub metadata: BTreeMap<String, Value>,
    pub terminal_for_user: bool,
    /// Earliest start delay for this LLM node in microseconds.
    pub min_start_delay_us: Option<f64>,
}

/// A non-dispatching node whose recorded `outputs` fold into `initial_state`.
#[derive(Debug, Clone, PartialEq)]
pub struct AuthoredReplayNode {
    pub outputs: Vec<String>,
    /// Recorded replay duration in milliseconds, folded into successor timing.
    pub duration_ms: f64,
    pub metadata: BTreeMap<String, Value>,
    /// Earliest start delay for this replay node in microseconds.
    pub min_start_delay_us: Option<f64>,
}

/// One authored edge: unconditional or model-independent conditional.
#[derive(Debug, Clone, PartialEq)]
pub enum AuthoredEdge {
    Static(AuthoredStaticEdge),
    Conditional(AuthoredConditionalEdge),
}

/// An unconditional edge; mirrors `graph::model::StaticEdge` delay anchors.
#[derive(Debug, Clone, PartialEq)]
pub struct AuthoredStaticEdge {
    pub source: String,
    pub target: String,
    /// Completion-anchored delay in microseconds.
    pub delay_after_predecessor_us: Option<f64>,
    /// Minimum-start delay in microseconds.
    pub min_start_delay_us: Option<f64>,
    /// Predecessor-start-anchored delay in microseconds.
    pub delay_after_predecessor_start_us: Option<f64>,
    /// Predecessor-first-token-anchored delay in microseconds.
    pub delay_after_predecessor_first_token_us: Option<f64>,
}

/// A conditional edge whose taken branch is resolved per trace at lowering.
#[derive(Debug, Clone, PartialEq)]
pub struct AuthoredConditionalEdge {
    pub source: String,
    pub branches: BTreeMap<String, BranchTargets>,
    pub branch_weights: Option<BTreeMap<String, f64>>,
    /// Completion-anchored delay in microseconds.
    pub delay_after_predecessor_us: Option<f64>,
    /// Minimum-start delay in microseconds.
    pub min_start_delay_us: Option<f64>,
    /// Predecessor-start-anchored delay in microseconds.
    pub delay_after_predecessor_start_us: Option<f64>,
    /// Predecessor-first-token-anchored delay in microseconds.
    pub delay_after_predecessor_first_token_us: Option<f64>,
}

/// One or more successor ids reached by a branch key.
#[derive(Debug, Clone, PartialEq)]
pub enum BranchTargets {
    One(String),
    Many(Vec<String>),
}

impl BranchTargets {
    /// The successor ids for this branch, in authored order.
    pub fn targets(&self) -> Vec<&str> {
        match self {
            BranchTargets::One(target) => vec![target.as_str()],
            BranchTargets::Many(targets) => targets.iter().map(String::as_str).collect(),
        }
    }

    /// The successor ids for this branch, in authored order, without collecting.
    ///
    /// Resolution walks this once per conditional edge per trace, so the
    /// borrowed view avoids a throwaway `Vec` on every trace.
    pub fn target_slice(&self) -> &[String] {
        match self {
            BranchTargets::One(target) => std::slice::from_ref(target),
            BranchTargets::Many(targets) => targets.as_slice(),
        }
    }
}

/// One authored prompt-grammar item.
#[derive(Debug, Clone, PartialEq)]
pub enum PromptGrammarItem {
    /// A bare `@channel` reference: splice the channel's value at this position.
    ChannelRef(String),
    /// Literal text projected into a message with the default `user` role.
    Text(String),
    /// A `{role, content}` message; content parts may themselves be `@channel`
    /// references interleaved with literal text.
    Message {
        role: String,
        content: Vec<MessagePart>,
    },
}

/// One part of a `{role, content}` message.
#[derive(Debug, Clone, PartialEq)]
pub enum MessagePart {
    /// A `@channel` splice reference.
    ChannelRef(String),
    /// Literal text.
    Text(String),
}

/// Per-trace resolution inputs and recorded state.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthoredTrace {
    pub id: String,
    #[serde(default, deserialize_with = "deserialize_initial_state")]
    pub initial_state: BTreeMap<String, Value>,
    #[serde(default, deserialize_with = "deserialize_selected_branches")]
    pub selected_branches: BTreeMap<String, String>,
    #[serde(default, deserialize_with = "deserialize_branch_distributions")]
    pub branch_distributions: Option<BTreeMap<String, BTreeMap<String, f64>>>,
    #[serde(default, deserialize_with = "deserialize_replay_outputs")]
    pub replay_outputs: BTreeMap<String, BTreeMap<String, Value>>,
    #[serde(default)]
    /// Trace arrival offset in seconds.
    pub arrival_time: Option<f64>,
    #[serde(default)]
    pub tags: Vec<String>,
}

// ---------------------------------------------------------------------------
// Raw decode layer (strict; converted into the clean model)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawDoc {
    graph: RawGraph,
    #[serde(default)]
    traces: Vec<AuthoredTrace>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGraph {
    #[serde(default, deserialize_with = "deserialize_state")]
    state: BTreeMap<String, RawChannelSpec>,
    #[serde(default, deserialize_with = "deserialize_nodes")]
    nodes: BTreeMap<String, RawNode>,
    #[serde(default)]
    edges: Vec<RawEdge>,
}

// A plain BTreeMap silently replaces earlier entries, so a repeated key
// discards an authored body or changes compiled routing with no diagnostic.
// Decode the same key and value types directly so YAML aliases and scalar-key
// coercions stay intact, but refuse an ambiguous identity before lowering can
// discard what it named. `what` is the identity kind used in the diagnostic.
fn deserialize_unique_map<'de, D, V>(
    deserializer: D,
    what: &'static str,
) -> Result<BTreeMap<String, V>, D::Error>
where
    D: serde::Deserializer<'de>,
    V: Deserialize<'de>,
{
    struct UniqueMapVisitor<V> {
        what: &'static str,
        value: PhantomData<fn() -> V>,
    }

    impl<'de, V> Visitor<'de> for UniqueMapVisitor<V>
    where
        V: Deserialize<'de>,
    {
        type Value = BTreeMap<String, V>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "a mapping of unique {}s", self.what)
        }

        fn visit_map<M>(self, mut map: M) -> Result<Self::Value, M::Error>
        where
            M: MapAccess<'de>,
        {
            use std::collections::btree_map::Entry;

            let mut entries = BTreeMap::new();
            while let Some(id) = map.next_key::<String>()? {
                match entries.entry(id) {
                    Entry::Occupied(entry) => {
                        return Err(de::Error::custom(format!(
                            "duplicate {} {:?}",
                            self.what,
                            entry.key()
                        )));
                    }
                    Entry::Vacant(entry) => {
                        entry.insert(map.next_value::<V>()?);
                    }
                }
            }
            Ok(entries)
        }
    }

    deserializer.deserialize_map(UniqueMapVisitor {
        what,
        value: PhantomData,
    })
}

// An optional identity map keeps `Option`'s absent/`null` tolerance while the
// present mapping still goes through the duplicate-rejecting visitor.
fn deserialize_unique_map_option<'de, D, V>(
    deserializer: D,
    what: &'static str,
) -> Result<Option<BTreeMap<String, V>>, D::Error>
where
    D: serde::Deserializer<'de>,
    V: Deserialize<'de>,
{
    struct OptionalUniqueMapVisitor<V> {
        what: &'static str,
        value: PhantomData<fn() -> V>,
    }

    impl<'de, V> Visitor<'de> for OptionalUniqueMapVisitor<V>
    where
        V: Deserialize<'de>,
    {
        type Value = Option<BTreeMap<String, V>>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "a mapping of unique {}s or null", self.what)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_none<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D2>(self, deserializer: D2) -> Result<Self::Value, D2::Error>
        where
            D2: serde::Deserializer<'de>,
        {
            deserialize_unique_map(deserializer, self.what).map(Some)
        }
    }

    deserializer.deserialize_option(OptionalUniqueMapVisitor {
        what,
        value: PhantomData,
    })
}

fn deserialize_nodes<'de, D>(deserializer: D) -> Result<BTreeMap<String, RawNode>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_unique_map(deserializer, "node id")
}

fn deserialize_state<'de, D>(deserializer: D) -> Result<BTreeMap<String, RawChannelSpec>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_unique_map(deserializer, "channel id")
}

fn deserialize_branches<'de, D>(
    deserializer: D,
) -> Result<Option<BTreeMap<String, BranchTargets>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_unique_map_option(deserializer, "branch id")
}

fn deserialize_branch_weights<'de, D>(
    deserializer: D,
) -> Result<Option<BTreeMap<String, f64>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_unique_map_option(deserializer, "branch id")
}

// The trace maps below are identity maps too: `initial_state` is keyed by the
// channel it seeds, `selected_branches` and `branch_distributions` by the edge
// source they pin, and `replay_outputs` by the replay node that produced them
// and, at the inner level, by the channel it recorded. A collapsed entry
// silently drops an authored channel value or recorded payload, or reroutes a
// trace, so each goes through the same rejecting decode. `metadata` is
// annotation-only and stays a plain `BTreeMap`.

fn deserialize_initial_state<'de, D>(deserializer: D) -> Result<BTreeMap<String, Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_unique_map(deserializer, "channel id")
}

fn deserialize_selected_branches<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_unique_map(deserializer, "edge source")
}

fn deserialize_replay_outputs<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, BTreeMap<String, Value>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let outputs: BTreeMap<String, UniqueChannelValues> =
        deserialize_unique_map(deserializer, "replay node id")?;
    Ok(outputs
        .into_iter()
        .map(|(node, values)| (node, values.0))
        .collect())
}

/// One replay node's recorded channel payloads, decoded with a unique channel id.
///
/// The inner map of `replay_outputs` is keyed by channel id and the fold
/// `remove`s each channel it consumes, so a collapsed inner key silently drops
/// the earlier recorded payload. Like `UniqueBranchWeights`, a newtype is what
/// carries the check to the inner level: a field-level `deserialize_with`
/// applies only to the outer mapping.
struct UniqueChannelValues(BTreeMap<String, Value>);

impl<'de> Deserialize<'de> for UniqueChannelValues {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserialize_unique_map(deserializer, "channel id").map(Self)
    }
}

/// One trace's per-branch weights, decoded with a unique branch id.
///
/// A newtype is what lets the inner map of `branch_distributions` reach the
/// duplicate-rejecting visitor: a field-level `deserialize_with` applies only to
/// the outer mapping, so the value type itself must carry the check.
struct UniqueBranchWeights(BTreeMap<String, f64>);

impl<'de> Deserialize<'de> for UniqueBranchWeights {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserialize_unique_map(deserializer, "branch id").map(Self)
    }
}

/// One trace's per-branch weights: edge source, then branch id.
type BranchDistributions = BTreeMap<String, BTreeMap<String, f64>>;

fn deserialize_branch_distributions<'de, D>(
    deserializer: D,
) -> Result<Option<BranchDistributions>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let distributions: Option<BTreeMap<String, UniqueBranchWeights>> =
        deserialize_unique_map_option(deserializer, "edge source")?;
    Ok(distributions.map(|distributions| {
        distributions
            .into_iter()
            .map(|(source, weights)| (source, weights.0))
            .collect()
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawChannelSpec {
    #[serde(rename = "type", default)]
    channel_type: Option<String>,
    #[serde(default)]
    reducer: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawNode {
    #[serde(default = "default_node_type")]
    node_type: String,
    #[serde(default)]
    prompt: Option<Vec<PromptGrammarItem>>,
    #[serde(default)]
    output: Option<String>,
    #[serde(default)]
    inputs: RawInputs,
    #[serde(default)]
    outputs: Option<Vec<String>>,
    #[serde(default)]
    streaming: Option<bool>,
    #[serde(default)]
    endpoint: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    duration_ms: Option<f64>,
    #[serde(default)]
    metadata: BTreeMap<String, Value>,
    // `Option` so a node kind can tell an authored `terminal_for_user` from an
    // absent one and reject it when it does not consume the field. The
    // deserializer keeps an explicit `null` an error, as a plain `bool` did.
    #[serde(default, deserialize_with = "deserialize_present_bool")]
    terminal_for_user: Option<bool>,
    #[serde(default)]
    min_start_delay_us: Option<f64>,
    // Accepted (engine-prediction comparators in authored fixtures) but not
    // consumed by lowering; declared so strict decode does not reject it.
    #[serde(default)]
    #[allow(dead_code)]
    expected: Option<Value>,
}

fn default_node_type() -> String {
    "llm".to_string()
}

/// Decode an optional field whose present value must be a non-null `bool`,
/// preserving presence so a node kind can refuse a field it does not consume.
fn deserialize_present_bool<'de, D>(deserializer: D) -> Result<Option<bool>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    bool::deserialize(deserializer).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawChannelRequirement {
    channel: String,
    #[serde(default = "default_raw_channel_count")]
    count: RawChannelCount,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawChannelCount {
    N(i64),
    Word(String),
}

fn default_raw_channel_count() -> RawChannelCount {
    RawChannelCount::N(1)
}

#[derive(Default)]
enum RawInputs {
    #[default]
    Absent,
    Present(Vec<RawChannelRequirement>),
}

impl<'de> Deserialize<'de> for RawInputs {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Vec::<RawChannelRequirement>::deserialize(deserializer).map(Self::Present)
    }
}

impl RawInputs {
    fn into_llm_requirements(self) -> Vec<RawChannelRequirement> {
        match self {
            Self::Absent => Vec::new(),
            Self::Present(inputs) => inputs,
        }
    }

    fn is_present(&self) -> bool {
        matches!(self, Self::Present(_))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEdge {
    source: String,
    #[serde(default)]
    target: Option<String>,
    #[serde(default, deserialize_with = "deserialize_branches")]
    branches: Option<BTreeMap<String, BranchTargets>>,
    #[serde(default, deserialize_with = "deserialize_branch_weights")]
    branch_weights: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    delay_after_predecessor_us: Option<f64>,
    #[serde(default)]
    min_start_delay_us: Option<f64>,
    #[serde(default)]
    delay_after_predecessor_start_us: Option<f64>,
    #[serde(default)]
    delay_after_predecessor_first_token_us: Option<f64>,
}

// `BranchTargets` decodes as an untagged shape (a scalar vs a sequence); the
// strict field checks that `deny_unknown_fields` provides live on the enclosing
// structs.
impl<'de> Deserialize<'de> for BranchTargets {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            One(String),
            Many(Vec<String>),
        }
        Ok(match Raw::deserialize(deserializer)? {
            Raw::One(target) => BranchTargets::One(target),
            Raw::Many(targets) => BranchTargets::Many(targets),
        })
    }
}

impl<'de> Deserialize<'de> for PromptGrammarItem {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(PromptGrammarVisitor)
    }
}

/// A string that only accepts a genuine YAML/JSON string scalar.
///
/// `String`'s own `Deserialize` calls `deserialize_str`, which serde_yaml
/// resolves for *any* scalar by its text, so an authored `role: 123` loaded as
/// `"123"`. `deserialize_any` surfaces the scalar's real type, and only the two
/// string visitors accept it.
struct StrictString(String);

impl<'de> Deserialize<'de> for StrictString {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(StrictStringVisitor)
    }
}

struct StrictStringVisitor;

impl<'de> Visitor<'de> for StrictStringVisitor {
    type Value = StrictString;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a string")
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(StrictString(value.to_owned()))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        Ok(StrictString(value))
    }
}

/// Typed prompt-item decode for the two disjoint authored shapes: a scalar
/// string, or a `{role, content}` mapping.
///
/// An untagged enum expresses the same rule in fewer lines, but serde buffers
/// the whole item into an intermediate `Content` tree before matching a
/// variant, which allocates a second copy of every message field on a path that
/// runs once per authored prompt item.
struct PromptGrammarVisitor;

impl<'de> Visitor<'de> for PromptGrammarVisitor {
    type Value = PromptGrammarItem;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a prompt string or a {role, content} message")
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(scalar_prompt_item(value.to_string()))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        Ok(scalar_prompt_item(value))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut role: Option<String> = None;
        let mut content: Option<Vec<MessagePart>> = None;
        while let Some(field) = map.next_key::<MessageField>()? {
            match field {
                MessageField::Role => {
                    if role.is_some() {
                        return Err(de::Error::duplicate_field("role"));
                    }
                    role = Some(map.next_value::<StrictString>()?.0);
                }
                MessageField::Content => {
                    if content.is_some() {
                        return Err(de::Error::duplicate_field("content"));
                    }
                    content = Some(map.next_value::<RawContent>()?.0);
                }
                MessageField::Ignore => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        let role = role.ok_or_else(|| de::Error::missing_field("role"))?;
        let content = content.ok_or_else(|| de::Error::missing_field("content"))?;
        Ok(PromptGrammarItem::Message { role, content })
    }
}

/// The `role`/`content` keys of an authored message.
enum MessageField {
    Role,
    Content,
    Ignore,
}

impl<'de> Deserialize<'de> for MessageField {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // Preserve numeric YAML keys instead of coercing them to strings via
        // serde_yaml's deserialize_identifier implementation.
        deserializer.deserialize_any(MessageFieldVisitor)
    }
}

struct MessageFieldVisitor;

impl<'de> Visitor<'de> for MessageFieldVisitor {
    type Value = MessageField;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("`role` or `content`")
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
        // Match the derived struct field visitor, including ignored unknown indices.
        Ok(match value {
            0 => MessageField::Role,
            1 => MessageField::Content,
            _ => MessageField::Ignore,
        })
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(match value {
            "role" => MessageField::Role,
            "content" => MessageField::Content,
            _ => MessageField::Ignore,
        })
    }
}

/// A message's `content`: one prompt string or a list of them.
struct RawContent(Vec<MessagePart>);

impl<'de> Deserialize<'de> for RawContent {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(RawContentVisitor)
    }
}

struct RawContentVisitor;

impl<'de> Visitor<'de> for RawContentVisitor {
    type Value = RawContent;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a prompt string or a list of prompt strings")
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(RawContent(vec![message_part(value.to_string())]))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        Ok(RawContent(vec![message_part(value)]))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Self::Value, A::Error> {
        // `size_hint` is a deserializer's guess, not a bound: a hostile or
        // buggy source can report a huge count and make this reserve far more
        // than the sequence holds. serde's convention is to cap the
        // pre-allocation; the vector still grows normally past the cap.
        const MAX_PREALLOC: usize = 1024;
        let mut parts = Vec::with_capacity(sequence.size_hint().unwrap_or(0).min(MAX_PREALLOC));
        while let Some(text) = sequence.next_element::<StrictString>()? {
            parts.push(message_part(text.0));
        }
        Ok(RawContent(parts))
    }
}

fn scalar_prompt_item(mut text: String) -> PromptGrammarItem {
    if text.starts_with('@') {
        // `@` is a single ASCII byte, so index 0 is a char boundary and the
        // marker can be dropped in place instead of copying the tail.
        text.remove(0);
        PromptGrammarItem::ChannelRef(text)
    } else {
        PromptGrammarItem::Text(text)
    }
}

fn message_part(mut text: String) -> MessagePart {
    if text.starts_with('@') {
        text.remove(0);
        MessagePart::ChannelRef(text)
    } else {
        MessagePart::Text(text)
    }
}

// ---------------------------------------------------------------------------
// Parse entry point + raw → clean conversion
// ---------------------------------------------------------------------------

/// Strictly decode an authored conditional-graph document from YAML or JSON.
///
/// YAML is a superset of JSON, so one `serde_yaml` pass accepts both wire forms.
pub fn parse_authored_graph(bytes: &[u8]) -> Result<AuthoredGraphDoc, ConditionalError> {
    convert_authored_graph(decode_authored_graph(bytes).map_err(ConditionalError::from)?)
}

pub(super) fn decode_authored_graph(bytes: &[u8]) -> Result<RawDoc, serde_yaml::Error> {
    serde_yaml::from_slice(bytes)
}

pub(super) fn convert_authored_graph(raw: RawDoc) -> Result<AuthoredGraphDoc, ConditionalError> {
    let mut nodes = BTreeMap::new();
    for (id, node) in raw.graph.nodes {
        let converted = convert_node(&id, node)?;
        // The authored id is already the destination key; move it instead of
        // cloning it once per node.
        nodes.insert(id, converted);
    }
    let mut state = BTreeMap::new();
    for (name, spec) in raw.graph.state {
        let converted = convert_channel_spec(&name, spec)?;
        state.insert(name, converted);
    }
    let edges = raw
        .graph
        .edges
        .into_iter()
        .map(convert_edge)
        .collect::<Result<Vec<_>, _>>()?;
    let conditional_sources: BTreeSet<&str> = edges
        .iter()
        .filter_map(|edge| match edge {
            AuthoredEdge::Conditional(conditional) => Some(conditional.source.as_str()),
            AuthoredEdge::Static(_) => None,
        })
        .collect();
    let replay_nodes: BTreeSet<&str> = nodes
        .iter()
        .filter_map(|(id, node)| match node {
            AuthoredNode::Replay(_) => Some(id.as_str()),
            AuthoredNode::Llm(_) => None,
        })
        .collect();
    for trace in &raw.traces {
        finite_optional_arrival_time(trace.arrival_time, &trace.id)?;
        for source in trace.selected_branches.keys() {
            if !conditional_sources.contains(source.as_str()) {
                return Err(ConditionalError::message(format!(
                    "trace {:?} selected_branches key {source:?} does not name a conditional edge source",
                    trace.id
                )));
            }
        }
        for node_id in trace.replay_outputs.keys() {
            if !replay_nodes.contains(node_id.as_str()) {
                return Err(ConditionalError::message(format!(
                    "trace {:?} replay_outputs key {node_id:?} does not name a replay node",
                    trace.id
                )));
            }
        }
        // Weights are sampled only for an edge the trace does not pin, so a
        // non-finite or negative weight on an edge every trace pins never
        // reaches `sample_weighted` and the document would validate. Checking
        // the contract here makes validity independent of which edges a trace
        // pins.
        if let Some(distributions) = &trace.branch_distributions {
            for (source, weights) in distributions {
                if !conditional_sources.contains(source.as_str()) {
                    return Err(ConditionalError::message(format!(
                        "trace {:?} branch_distributions key {source:?} does not name a conditional edge source",
                        trace.id
                    )));
                }
                validate_branch_weights(weights, source)?;
                for edge in &edges {
                    if let AuthoredEdge::Conditional(conditional) = edge
                        && conditional.source.as_str() == source.as_str()
                    {
                        validate_branch_key_sets(weights, &conditional.branches, source).map_err(
                            |error| {
                                ConditionalError::message(format!("trace {:?} {error}", trace.id))
                            },
                        )?;
                    }
                }
            }
        }
    }
    Ok(AuthoredGraphDoc {
        graph: AuthoredGraph {
            state,
            nodes,
            edges,
        },
        traces: raw.traces,
    })
}

fn convert_channel_spec(
    name: &str,
    spec: RawChannelSpec,
) -> Result<AuthoredChannelSpec, ConditionalError> {
    let channel_type = match spec.channel_type.as_deref() {
        None | Some("text") | Some("json") => ChannelType::Text,
        Some("messages") => ChannelType::Messages,
        // Image content rides as message parts / segment bytes; there is no
        // runtime image channel type to preserve.
        Some("image") => ChannelType::Messages,
        Some(other) => {
            return Err(ConditionalError::message(format!(
                "channel {name:?} has unsupported type {other:?} (text|messages|json|image)"
            )));
        }
    };
    let reducer = match spec.reducer.as_deref() {
        None | Some("overwrite") => ReducerName::Overwrite,
        Some("add_messages") => ReducerName::AddMessages,
        Some(other) => {
            return Err(ConditionalError::message(format!(
                "channel {name:?} has unsupported reducer {other:?} (overwrite|add_messages)"
            )));
        }
    };
    Ok(AuthoredChannelSpec {
        channel_type,
        reducer,
    })
}

/// Reject authored node metadata that collides with an executor-reserved key.
///
/// An authored conditional graph's `metadata` is copied verbatim into
/// [`aiperf_core::model::graph::model::LlmNode::metadata`], and the executor and runtime
/// read a small set of reserved keys out of that same map. An ordinary
/// annotation that happens to be named `planned_abort_after_ms` would silently
/// turn the node's cancellation into a successful empty output, and one named
/// `agent_record` or `agent_dependencies` would rewrite its failure accounting.
/// Those keys are written only by the generated-agent lowering, so a
/// conditional graph that sets one is a mistake or an attempt to forge
/// execution state; either way it fails closed here rather than at dispatch.
fn reject_reserved_metadata(
    id: &str,
    metadata: &BTreeMap<String, Value>,
) -> Result<(), ConditionalError> {
    match reserved_executor_metadata_key(metadata) {
        None => Ok(()),
        Some(key) => Err(ConditionalError::message(format!(
            "node {id:?} metadata key {key:?} is reserved for executor use"
        ))),
    }
}

fn convert_node(id: &str, node: RawNode) -> Result<AuthoredNode, ConditionalError> {
    reject_reserved_metadata(id, &node.metadata)?;
    match node.node_type.as_str() {
        "llm" => {
            if node.outputs.is_some() {
                return Err(ConditionalError::message(format!(
                    "llm node {id:?} must use scalar `output`, not `outputs`"
                )));
            }
            if node.duration_ms.is_some() {
                return Err(ConditionalError::message(format!(
                    "llm node {id:?} cannot set `duration_ms` (replay-only)"
                )));
            }
            let prompt = node.prompt.ok_or_else(|| {
                ConditionalError::message(format!("llm node {id:?} is missing `prompt`"))
            })?;
            let output = node.output.ok_or_else(|| {
                ConditionalError::message(format!("llm node {id:?} is missing `output`"))
            })?;
            if node
                .endpoint
                .as_deref()
                .is_some_and(|endpoint| endpoint.trim().is_empty())
            {
                return Err(ConditionalError::message(format!(
                    "llm node {id:?} endpoint must not be empty"
                )));
            }
            let min_start_delay_us =
                finite_optional_node_timing(node.min_start_delay_us, "min_start_delay_us", id)?;
            let max_tokens = validate_node_max_tokens(node.max_tokens, id)?;
            Ok(AuthoredNode::Llm(AuthoredLlmNode {
                prompt,
                output,
                inputs: convert_input_requirements(id, node.inputs.into_llm_requirements())?,
                streaming: node.streaming.unwrap_or(true),
                endpoint: node.endpoint,
                max_tokens,
                metadata: node.metadata,
                terminal_for_user: node.terminal_for_user.unwrap_or(false),
                min_start_delay_us,
            }))
        }
        "replay" => {
            let outputs = node.outputs.ok_or_else(|| {
                ConditionalError::message(format!("replay node {id:?} is missing `outputs`"))
            })?;
            if outputs.is_empty() {
                return Err(ConditionalError::message(format!(
                    "replay node {id:?} declares no output channels"
                )));
            }
            // A replay node never dispatches, so the LLM-only fields have no
            // effect. Refuse them instead of silently dropping them: the `llm`
            // arm already refuses the replay-only fields, and an
            // accepted-but-ignored key makes the author believe it took effect.
            for (field, authored) in [
                ("streaming", node.streaming.is_some()),
                ("endpoint", node.endpoint.is_some()),
                ("max_tokens", node.max_tokens.is_some()),
                ("terminal_for_user", node.terminal_for_user.is_some()),
            ] {
                if authored {
                    return Err(ConditionalError::message(format!(
                        "replay node {id:?} cannot set `{field}` (llm-only)"
                    )));
                }
            }
            if node.inputs.is_present() {
                return Err(ConditionalError::message(format!(
                    "replay node {id:?} cannot set `inputs`"
                )));
            }
            if node.prompt.is_some() {
                return Err(ConditionalError::message(format!(
                    "replay node {id:?} cannot set `prompt`"
                )));
            }
            if node.output.is_some() {
                return Err(ConditionalError::message(format!(
                    "replay node {id:?} must use `outputs`, not scalar `output`"
                )));
            }
            let min_start_delay_us =
                finite_optional_node_timing(node.min_start_delay_us, "min_start_delay_us", id)?;
            let duration_ms = finite_replay_duration(node.duration_ms.unwrap_or(0.0), id)?;
            Ok(AuthoredNode::Replay(AuthoredReplayNode {
                outputs,
                duration_ms,
                metadata: node.metadata,
                min_start_delay_us,
            }))
        }
        other => Err(ConditionalError::message(format!(
            "node {id:?} has unknown node_type {other:?} (llm|replay)"
        ))),
    }
}

fn convert_input_requirements(
    node_id: &str,
    inputs: Vec<RawChannelRequirement>,
) -> Result<Vec<ChannelRequirement>, ConditionalError> {
    inputs
        .into_iter()
        .enumerate()
        .map(|(index, input)| {
            let count = match input.count {
                RawChannelCount::N(count) => Count::N(count),
                RawChannelCount::Word(word) => Count::Word(word),
            };
            count.validate().map_err(|error| {
                ConditionalError::message(format!(
                    "llm node {node_id:?} inputs[{index}].count is invalid: {error}"
                ))
            })?;
            Ok(ChannelRequirement {
                channel: input.channel,
                count,
            })
        })
        .collect()
}

fn convert_edge(edge: RawEdge) -> Result<AuthoredEdge, ConditionalError> {
    let RawEdge {
        source,
        target,
        branches,
        branch_weights,
        delay_after_predecessor_us,
        min_start_delay_us,
        delay_after_predecessor_start_us,
        delay_after_predecessor_first_token_us,
    } = edge;
    let delay_after_predecessor_us = finite_optional_timing(
        delay_after_predecessor_us,
        "delay_after_predecessor_us",
        &source,
    )?;
    let min_start_delay_us =
        finite_optional_timing(min_start_delay_us, "min_start_delay_us", &source)?;
    let delay_after_predecessor_start_us = finite_optional_timing(
        delay_after_predecessor_start_us,
        "delay_after_predecessor_start_us",
        &source,
    )?;
    let delay_after_predecessor_first_token_us = finite_optional_timing(
        delay_after_predecessor_first_token_us,
        "delay_after_predecessor_first_token_us",
        &source,
    )?;
    match (target, branches) {
        (Some(target), None) => {
            // A static edge has no branches, so a weight map on it names nothing
            // to sample and would be dropped without a trace. Refusing it is the
            // sibling of the `target` + `branches` refusal below, and it keeps
            // the conversion-time weight contract whole: every authored weight
            // map is checked where the document is converted, so a weight on an
            // edge no trace samples cannot slip through by being discarded
            // before `validate_branch_weights` ever sees it.
            if branch_weights.is_some() {
                return Err(ConditionalError::message(format!(
                    "edge from {source:?} sets `branch_weights` without `branches`"
                )));
            }
            Ok(AuthoredEdge::Static(AuthoredStaticEdge {
                source,
                target,
                delay_after_predecessor_us,
                min_start_delay_us,
                delay_after_predecessor_start_us,
                delay_after_predecessor_first_token_us,
            }))
        }
        (None, Some(branches)) => {
            if branches.is_empty() {
                return Err(ConditionalError::message(format!(
                    "conditional edge from {source:?} declares no branches"
                )));
            }
            // Timing values on the same edge are already refused at conversion;
            // weights get the same treatment so an edge no trace samples cannot
            // carry a value that would be refused as soon as it is sampled.
            if let Some(weights) = &branch_weights {
                validate_branch_weights(weights, &source)?;
                validate_branch_key_sets(weights, &branches, &source)?;
            }
            Ok(AuthoredEdge::Conditional(AuthoredConditionalEdge {
                source,
                branches,
                branch_weights,
                delay_after_predecessor_us,
                min_start_delay_us,
                delay_after_predecessor_start_us,
                delay_after_predecessor_first_token_us,
            }))
        }
        (Some(_), Some(_)) => Err(ConditionalError::message(format!(
            "edge from {source:?} sets both `target` and `branches`"
        ))),
        (None, None) => Err(ConditionalError::message(format!(
            "edge from {source:?} sets neither `target` nor `branches`"
        ))),
    }
}

/// Validate one authored weight map's values where the document is converted.
///
/// The sampler refuses these values too, but it only runs for an edge the trace
/// does not pin, so the same document would validate or fail depending on
/// whether a trace still pins that edge. The companion key-set check below also
/// reconciles the map with its declared branches.
fn validate_branch_weights(
    weights: &BTreeMap<String, f64>,
    source: &str,
) -> Result<(), ConditionalError> {
    if weights.values().any(|weight| !weight.is_finite()) {
        return Err(ConditionalError::message(format!(
            "branch weights for source {source:?} must all be finite"
        )));
    }
    if weights.values().any(|weight| *weight < 0.0) {
        return Err(ConditionalError::message(format!(
            "branch weights for source {source:?} must be non-negative"
        )));
    }
    Ok(())
}

/// Reject weights for undeclared branches without requiring an exhaustive map.
///
/// Omitted branches are disabled, just as they are with an explicit zero
/// weight. An empty map declares nothing and is refused only if a trace has to
/// sample it. Checking unknown keys before sampling prevents the same document
/// from passing for one seed and failing for another.
fn validate_branch_key_sets(
    weights: &BTreeMap<String, f64>,
    branches: &BTreeMap<String, BranchTargets>,
    source: &str,
) -> Result<(), ConditionalError> {
    if let Some(key) = weights.keys().find(|key| !branches.contains_key(*key)) {
        return Err(ConditionalError::message(format!(
            "branch weights for source {source:?} contain unknown branch key {key:?}"
        )));
    }
    Ok(())
}

fn finite_optional_timing(
    value: Option<f64>,
    field: &str,
    source: &str,
) -> Result<Option<f64>, ConditionalError> {
    if let Some(value) = value {
        validate_microseconds(value).map_err(|error| match error {
            TimingRangeError::NonFinite => {
                ConditionalError::message(format!("{field} must be finite on edge from {source:?}"))
            }
            TimingRangeError::OutsideI64Nanoseconds => ConditionalError::message(format!(
                "{field} must fit i64 nanoseconds on edge from {source:?}"
            )),
        })?;
    }
    Ok(value)
}

fn finite_optional_node_timing(
    value: Option<f64>,
    field: &str,
    node_id: &str,
) -> Result<Option<f64>, ConditionalError> {
    if let Some(value) = value {
        validate_microseconds(value).map_err(|error| match error {
            TimingRangeError::NonFinite => {
                ConditionalError::message(format!("{field} must be finite on node {node_id:?}"))
            }
            TimingRangeError::OutsideI64Nanoseconds => ConditionalError::message(format!(
                "{field} must fit i64 nanoseconds on node {node_id:?}"
            )),
        })?;
    }
    Ok(value)
}

/// Bound an authored LLM node's output budget the way its `dag_jsonl` sibling is.
///
/// `dag_jsonl` decodes a turn's `max_tokens` as `Option<u32>` and refuses zero
/// by name (`aiperf_workloads::graph::dag_source`). This format
/// accepted any `usize`. Nothing floors zero on this path: the value is copied
/// through conversion and folding to a zero-token completion budget that asks
/// for no output at all, so it is refused by name here as well, and a value
/// past the ceiling is refused instead of driving a proportional number of
/// virtual steps with no diagnostic. Refusing both here
/// keeps the two authored graph formats telling the user the same thing. The
/// bound applies only to a `conditional_graph` node's own `max_tokens`: a
/// dataset or prompt `osl` is a distribution spec, and the expected value that
/// becomes the request's completion budget is bounded at the same `u32`
/// ceiling where that budget is prepared, not here. `u32::MAX` is still
/// accepted.
fn validate_node_max_tokens(
    max_tokens: Option<usize>,
    node_id: &str,
) -> Result<Option<usize>, ConditionalError> {
    if let Some(value) = max_tokens {
        if value == 0 {
            return Err(ConditionalError::message(format!(
                "llm node {node_id:?} max_tokens must be positive"
            )));
        }
        if value > u32::MAX as usize {
            return Err(ConditionalError::message(format!(
                "llm node {node_id:?} max_tokens ({value}) exceeds the maximum of {}, \
                 the same ceiling a dag_jsonl turn's max_tokens has",
                u32::MAX
            )));
        }
    }
    Ok(max_tokens)
}

fn finite_replay_duration(value: f64, node_id: &str) -> Result<f64, ConditionalError> {
    validate_milliseconds(value).map_err(|error| match error {
        TimingRangeError::NonFinite => ConditionalError::message(format!(
            "duration_ms must be finite on replay node {node_id:?}"
        )),
        TimingRangeError::OutsideI64Nanoseconds => ConditionalError::message(format!(
            "duration_ms must fit i64 nanoseconds on replay node {node_id:?}"
        )),
    })?;
    Ok(value)
}

fn finite_optional_arrival_time(
    value: Option<f64>,
    trace_id: &str,
) -> Result<Option<f64>, ConditionalError> {
    if let Some(value) = value {
        validate_seconds(value).map_err(|error| match error {
            TimingRangeError::NonFinite => ConditionalError::message(format!(
                "arrival_time must be finite on trace {trace_id:?}"
            )),
            TimingRangeError::OutsideI64Nanoseconds => ConditionalError::message(format!(
                "arrival_time must fit i64 nanoseconds on trace {trace_id:?}"
            )),
        })?;
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOC: &str = r#"
graph:
  state:
    messages: {type: messages, reducer: add_messages}
    intent: {type: text}
    raw_results: {type: json}
  nodes:
    route:
      node_type: llm
      prompt:
        - {role: system, content: "Classify intent."}
        - "@messages"
      output: intent
      streaming: false
    tool_exec:
      node_type: replay
      outputs: [raw_results, brand_cands]
      duration_ms: 80
  edges:
    - {source: START, target: route}
    - {source: route, branches: {shopping: plan, non_shopping: END}}
traces:
  - id: t-shopping
    selected_branches: {route: shopping}
    initial_state: {query_text: "find cheaper"}
    replay_outputs:
      tool_exec: {raw_results: [], brand_cands: "Nike, Adidas"}
"#;

    #[test]
    fn rejects_duplicate_node_ids_in_json_and_yaml() {
        for source in [
            r#"{"graph":{"nodes":{"a":{"prompt":["first"],"output":"out"},"a":{"prompt":["second"],"output":"out"}}}}"#,
            "graph:\n  nodes:\n    a: {prompt: [first], output: out}\n    a: {prompt: [second], output: out}\n",
        ] {
            let error = parse_authored_graph(source.as_bytes())
                .expect_err("duplicate node ids must not discard an authored node");
            assert!(
                error.to_string().contains("duplicate node id \"a\""),
                "the diagnostic names the duplicate: {error}"
            );
        }
    }

    #[test]
    fn duplicate_node_ids_check_preserves_yaml_aliases_and_scalar_keys() {
        let source = "graph:\n  state: {a: {type: text}}\n  nodes:\n    a: &node {prompt: [hello], output: a, metadata: {a: annotation}}\n    42: *node\n";
        let doc = parse_authored_graph(source.as_bytes())
            .expect("distinct node ids may share an alias and keys in other mappings");
        assert_eq!(doc.graph.nodes.len(), 2);
        assert!(doc.graph.nodes.contains_key("a"));
        assert!(doc.graph.nodes.contains_key("42"));
        // The alias decodes the anchor's body, not an empty node: comparing the
        // two nodes proves the visitor read the aliased value at all.
        assert_eq!(doc.graph.nodes["42"], doc.graph.nodes["a"]);
    }

    #[test]
    fn rejects_duplicate_state_channel_ids_in_json_and_yaml() {
        for source in [
            r#"{"graph":{"state":{"a":{"type":"text"},"a":{"type":"json"}}}}"#,
            "graph:\n  state:\n    a: {type: text}\n    a: {type: json}\n",
        ] {
            let error = parse_authored_graph(source.as_bytes())
                .expect_err("a duplicate channel id must not discard an authored spec");
            assert!(
                error.to_string().contains("duplicate channel id \"a\""),
                "the diagnostic names the duplicate: {error}"
            );
        }
    }

    #[test]
    fn rejects_duplicate_branch_ids_in_json_and_yaml() {
        // A collapsed `branches` map silently changes compiled routing: the
        // second target wins with no diagnostic.
        for source in [
            r#"{"graph":{"nodes":{"a":{"prompt":["x"],"output":"out"},"b":{"prompt":["x"],"output":"out"}},"edges":[{"source":"START","branches":{"shopping":"a","shopping":"b"}}]}}"#,
            "graph:\n  nodes:\n    a: {prompt: [x], output: out}\n    b: {prompt: [x], output: out}\n  edges:\n    - {source: START, branches: {shopping: a, shopping: b}}\n",
        ] {
            let error = parse_authored_graph(source.as_bytes())
                .expect_err("a duplicate branch id must not silently reroute an edge");
            assert!(
                error
                    .to_string()
                    .contains("duplicate branch id \"shopping\""),
                "the diagnostic names the duplicate: {error}"
            );
        }
    }

    #[test]
    fn rejects_duplicate_branch_weight_ids_in_json_and_yaml() {
        for source in [
            r#"{"graph":{"nodes":{"a":{"prompt":["x"],"output":"out"}},"edges":[{"source":"START","branches":{"shopping":"a"},"branch_weights":{"shopping":0.5,"shopping":0.25}}]}}"#,
            "graph:\n  nodes:\n    a: {prompt: [x], output: out}\n  edges:\n    - {source: START, branches: {shopping: a}, branch_weights: {shopping: 0.5, shopping: 0.25}}\n",
        ] {
            let error = parse_authored_graph(source.as_bytes())
                .expect_err("a duplicate branch weight must not silently drop a weight");
            assert!(
                error
                    .to_string()
                    .contains("duplicate branch id \"shopping\""),
                "the diagnostic names the duplicate: {error}"
            );
        }
    }

    #[test]
    fn unique_identity_maps_still_accept_numeric_keys_and_shared_names() {
        // Scalar-key coercion, the same name in independent mappings, and an
        // explicit `null` on the optional branch maps all stay accepted.
        let source = "graph:\n  state: {a: {type: text}, 42: {type: json}}\n  nodes:\n    a: {prompt: [hello], output: a}\n  edges:\n    - {source: START, target: a, branches: null, branch_weights: null}\n    - {source: a, branches: {taken: END}}\n    - {source: a, branches: {taken: END}}\n";
        let doc = parse_authored_graph(source.as_bytes())
            .expect("independent mappings may reuse a name and optional maps may be null");
        assert_eq!(doc.graph.state.len(), 2);
        assert!(doc.graph.state.contains_key("42"));
        assert_eq!(doc.graph.edges.len(), 3);
    }

    #[test]
    fn rejects_duplicate_trace_initial_state_channel_ids_in_json_and_yaml() {
        // A collapsed `initial_state` silently drops an authored initial value.
        for source in [
            r#"{"graph":{},"traces":[{"id":"t","initial_state":{"query_text":"first","query_text":"second"}}]}"#,
            "graph: {}\ntraces:\n  - id: t\n    initial_state: {query_text: first, query_text: second}\n",
        ] {
            let error = parse_authored_graph(source.as_bytes())
                .expect_err("a duplicate channel id must not drop an authored initial value");
            assert!(
                error
                    .to_string()
                    .contains("duplicate channel id \"query_text\""),
                "the diagnostic names the duplicate: {error}"
            );
        }
    }

    #[test]
    fn rejects_duplicate_trace_selected_branch_sources_in_json_and_yaml() {
        // `selected_branches` is keyed by edge source: a collapsed entry pins
        // the later branch with no diagnostic, exactly the silent reroute the
        // edge `branches` map already rejects.
        for source in [
            r#"{"graph":{},"traces":[{"id":"t","selected_branches":{"route":"shopping","route":"non_shopping"}}]}"#,
            "graph: {}\ntraces:\n  - id: t\n    selected_branches: {route: shopping, route: non_shopping}\n",
        ] {
            let error = parse_authored_graph(source.as_bytes())
                .expect_err("a duplicate edge source must not silently reroute a trace");
            assert!(
                error
                    .to_string()
                    .contains("duplicate edge source \"route\""),
                "the diagnostic names the duplicate: {error}"
            );
        }
    }

    #[test]
    fn rejects_duplicate_trace_branch_distribution_sources_in_json_and_yaml() {
        // The outer level is keyed by edge source; a collapse changes which
        // distribution `sample_weighted` reads for that edge.
        for source in [
            r#"{"graph":{},"traces":[{"id":"t","branch_distributions":{"route":{"shopping":0.5},"route":{"non_shopping":0.5}}}]}"#,
            "graph: {}\ntraces:\n  - id: t\n    branch_distributions: {route: {shopping: 0.5}, route: {non_shopping: 0.5}}\n",
        ] {
            let error = parse_authored_graph(source.as_bytes())
                .expect_err("a duplicate edge source must not silently replace a distribution");
            assert!(
                error
                    .to_string()
                    .contains("duplicate edge source \"route\""),
                "the diagnostic names the duplicate: {error}"
            );
        }
    }

    #[test]
    fn rejects_duplicate_trace_branch_distribution_branch_ids_in_json_and_yaml() {
        // The inner level is keyed by branch id; a collapse changes the weight
        // the sampler sees for that branch.
        for source in [
            r#"{"graph":{},"traces":[{"id":"t","branch_distributions":{"route":{"shopping":0.5,"shopping":0.25}}}]}"#,
            "graph: {}\ntraces:\n  - id: t\n    branch_distributions: {route: {shopping: 0.5, shopping: 0.25}}\n",
        ] {
            let error = parse_authored_graph(source.as_bytes())
                .expect_err("a duplicate branch id must not silently drop a sampled weight");
            assert!(
                error
                    .to_string()
                    .contains("duplicate branch id \"shopping\""),
                "the diagnostic names the duplicate: {error}"
            );
        }
    }

    #[test]
    fn rejects_duplicate_trace_replay_output_node_ids_in_json_and_yaml() {
        // `replay_outputs` is keyed by replay node id and the fold removes the
        // entry it consumes, so a collapse silently drops a recorded payload.
        for source in [
            r#"{"graph":{},"traces":[{"id":"t","replay_outputs":{"tool_exec":{"raw_results":[]},"tool_exec":{"raw_results":["x"]}}}]}"#,
            "graph: {}\ntraces:\n  - id: t\n    replay_outputs: {tool_exec: {raw_results: []}, tool_exec: {raw_results: [x]}}\n",
        ] {
            let error = parse_authored_graph(source.as_bytes())
                .expect_err("a duplicate replay node id must not drop a recorded payload");
            assert!(
                error
                    .to_string()
                    .contains("duplicate replay node id \"tool_exec\""),
                "the diagnostic names the duplicate: {error}"
            );
        }
    }

    #[test]
    fn rejects_duplicate_trace_replay_output_channel_ids_in_json_and_yaml() {
        // The inner level is keyed by channel id and the fold `remove`s each
        // channel it consumes, so a collapse silently drops the earlier
        // recorded payload for that channel.
        for source in [
            r#"{"graph":{},"traces":[{"id":"t","replay_outputs":{"tool_exec":{"results":["a"],"results":["b"]}}}]}"#,
            "graph: {}\ntraces:\n  - id: t\n    replay_outputs: {tool_exec: {results: [a], results: [b]}}\n",
        ] {
            let error = parse_authored_graph(source.as_bytes())
                .expect_err("a duplicate channel id must not drop a recorded payload");
            assert!(
                error
                    .to_string()
                    .contains("duplicate channel id \"results\""),
                "the diagnostic names the duplicate: {error}"
            );
        }
    }

    #[test]
    fn trace_identity_maps_still_accept_numeric_keys_and_shared_names() {
        // The same rules the graph-block maps keep: scalar-key coercion, one
        // name reused across independent mappings (channel id, edge source and
        // replay node id are different identity spaces), and an explicit `null`
        // distribution.
        let source = "graph:\n  state: {a: {type: text}}\n  nodes:\n    a: {node_type: replay, outputs: [a]}\n  edges:\n    - {source: START, target: a}\n    - {source: a, branches: {taken: END, other: END}}\ntraces:\n  - id: t\n    initial_state: {a: 1, 42: 2}\n    selected_branches: {a: taken}\n    branch_distributions: null\n    replay_outputs: {a: {a: 1}}\n  - id: u\n    initial_state: {a: 3}\n    selected_branches: {a: other}\n    branch_distributions: {a: {taken: 0.5, other: 0.0}}\n    replay_outputs: {}\n";
        let doc = parse_authored_graph(source.as_bytes())
            .expect("distinct trace identity maps may reuse a name and be null");
        assert_eq!(doc.traces.len(), 2);
        assert_eq!(doc.traces[0].initial_state.len(), 2);
        assert!(doc.traces[0].initial_state.contains_key("42"));
        assert_eq!(doc.traces[0].selected_branches["a"], "taken");
        assert!(doc.traces[0].branch_distributions.is_none());
        assert_eq!(
            doc.traces[1].branch_distributions.as_ref().unwrap()["a"]["taken"],
            0.5
        );
        assert_eq!(doc.traces[0].replay_outputs["a"]["a"], 1);
    }

    #[test]
    fn rejects_non_finite_edge_timing_at_decode() {
        for field in [
            "delay_after_predecessor_us",
            "min_start_delay_us",
            "delay_after_predecessor_start_us",
            "delay_after_predecessor_first_token_us",
        ] {
            for value in [".nan", ".inf", "-.inf"] {
                let source = format!(
                    "graph:\n  nodes: {{n: {{prompt: [x], output: out}}}}\n  edges:\n    - {{source: START, target: n, {field}: {value}}}\n"
                );
                let error = parse_authored_graph(source.as_bytes()).expect_err("non-finite timing");
                assert!(
                    error
                        .to_string()
                        .contains(&format!("{field} must be finite"))
                );
                assert!(error.to_string().contains("edge from \"START\""));
            }
        }

        for field in [
            "delay_after_predecessor_us",
            "min_start_delay_us",
            "delay_after_predecessor_start_us",
            "delay_after_predecessor_first_token_us",
        ] {
            for value in [".nan", ".inf", "-.inf"] {
                let source = format!(
                    "graph:\n  nodes: {{n: {{prompt: [x], output: out}}}}\n  edges:\n    - {{source: START, branches: {{taken: n}}, {field}: {value}}}\n    - {{source: n, target: END}}\ntraces:\n  - {{id: t, selected_branches: {{START: taken}}}}\n"
                );
                let error = parse_authored_graph(source.as_bytes()).expect_err("non-finite timing");
                assert!(
                    error
                        .to_string()
                        .contains(&format!("{field} must be finite"))
                );
                assert!(error.to_string().contains("edge from \"START\""));
            }
        }
    }

    #[test]
    fn rejects_non_finite_node_timing_at_decode() {
        for value in [".nan", ".inf", "-.inf"] {
            let source = format!(
                "graph:\n  nodes: {{n: {{prompt: [x], output: out, min_start_delay_us: {value}}}}}\n  edges:\n    - {{source: START, target: n}}\n"
            );
            let error = parse_authored_graph(source.as_bytes()).expect_err("non-finite timing");
            assert!(
                error
                    .to_string()
                    .contains("min_start_delay_us must be finite on node \"n\"")
            );
        }
    }

    #[test]
    fn rejects_non_finite_replay_duration_and_arrival_time_at_decode() {
        for value in [".nan", ".inf", "-.inf"] {
            let duration_source = format!(
                "graph:\n  nodes: {{replay: {{node_type: replay, outputs: [out], duration_ms: {value}}}}}\n"
            );
            let error = parse_authored_graph(duration_source.as_bytes())
                .expect_err("non-finite replay duration");
            assert!(
                error
                    .to_string()
                    .contains("duration_ms must be finite on replay node \"replay\"")
            );

            let arrival_source = format!(
                "graph:\n  nodes: {{node: {{prompt: [x], output: out}}}}\n  edges:\n    - {{source: START, target: node}}\ntraces:\n  - {{id: trace, arrival_time: {value}}}\n"
            );
            let error = parse_authored_graph(arrival_source.as_bytes())
                .expect_err("non-finite arrival time");
            assert!(
                error
                    .to_string()
                    .contains("arrival_time must be finite on trace \"trace\"")
            );
        }

        let out_of_range = br#"
graph:
  nodes: {node: {prompt: [x], output: out}}
  edges: [{source: START, target: node}]
traces: [{id: trace, arrival_time: 1e20}]
"#;
        let error = parse_authored_graph(out_of_range).expect_err("arrival time out of range");
        assert!(
            error
                .to_string()
                .contains("arrival_time must fit i64 nanoseconds")
        );

        let max_boundary = br#"
graph:
  nodes: {node: {prompt: [x], output: out}}
  edges: [{source: START, target: node}]
traces: [{id: trace, arrival_time: 9223372036.854776}]
"#;
        let error = parse_authored_graph(max_boundary).expect_err("arrival time i64 boundary");
        assert!(
            error
                .to_string()
                .contains("arrival_time must fit i64 nanoseconds")
        );
    }

    #[test]
    fn rejects_every_authored_timing_unit_outside_signed_nanoseconds() {
        for field in [
            "delay_after_predecessor_us",
            "min_start_delay_us",
            "delay_after_predecessor_start_us",
            "delay_after_predecessor_first_token_us",
        ] {
            let source = format!(
                "graph:\n  nodes: {{n: {{prompt: [x], output: out}}}}\n  edges:\n    - {{source: START, target: n, {field}: 1e20}}\n"
            );
            let error = parse_authored_graph(source.as_bytes()).expect_err("edge timing range");
            assert!(
                error
                    .to_string()
                    .contains(&format!("{field} must fit i64 nanoseconds"))
            );
        }

        let node_error = parse_authored_graph(
            b"graph:\n  nodes: {n: {prompt: [x], output: out, min_start_delay_us: -1e20}}\n",
        )
        .expect_err("node timing range");
        assert!(
            node_error
                .to_string()
                .contains("min_start_delay_us must fit i64 nanoseconds on node \"n\"")
        );

        let duration_error = parse_authored_graph(
            b"graph:\n  nodes: {r: {node_type: replay, outputs: [out], duration_ms: -1e20}}\n",
        )
        .expect_err("replay duration range");
        assert!(
            duration_error
                .to_string()
                .contains("duration_ms must fit i64 nanoseconds on replay node \"r\"")
        );
    }

    #[test]
    fn public_error_tuple_source_compatibility() {
        let conditional = ConditionalError("conditional".to_owned());
        assert_eq!(conditional.0, "conditional");
    }

    #[test]
    fn decodes_minimal_conditional_doc() {
        let doc = parse_authored_graph(DOC.as_bytes()).unwrap();
        assert_eq!(doc.traces.len(), 1);
        assert_eq!(doc.traces[0].id, "t-shopping");
        assert_eq!(
            doc.traces[0]
                .selected_branches
                .get("route")
                .map(String::as_str),
            Some("shopping")
        );
        // route is an LLM node with a static prompt message then a channel ref.
        let AuthoredNode::Llm(route) = &doc.graph.nodes["route"] else {
            panic!("route must be an llm node");
        };
        assert_eq!(route.output, "intent");
        assert!(!route.streaming);
        assert_eq!(route.prompt.len(), 2);
        assert!(matches!(route.prompt[1], PromptGrammarItem::ChannelRef(ref c) if c == "messages"));
        // tool_exec is a replay node with two output channels.
        let AuthoredNode::Replay(tool) = &doc.graph.nodes["tool_exec"] else {
            panic!("tool_exec must be a replay node");
        };
        assert_eq!(tool.outputs, vec!["raw_results", "brand_cands"]);
        assert_eq!(tool.duration_ms, 80.0);
        // json channel collapses to Text.
        assert_eq!(
            doc.graph.state["raw_results"].channel_type,
            ChannelType::Text
        );
        assert_eq!(
            doc.graph.state["messages"].channel_type,
            ChannelType::Messages
        );
    }

    #[test]
    fn rejects_unknown_trace_reference_keys_at_conversion() {
        let unknown_pin = DOC.replace(
            "selected_branches: {route: shopping}",
            "selected_branches: {rout: shopping}",
        );
        let error = parse_authored_graph(unknown_pin.as_bytes())
            .expect_err("a pin for an unknown source must not fall through to weighted sampling");
        assert!(
            error.to_string().contains(
                r#"trace "t-shopping" selected_branches key "rout" does not name a conditional edge source"#
            ),
            "the refusal names the trace and unknown pin: {error}"
        );

        let unknown_distribution = DOC.replace(
            "selected_branches: {route: shopping}",
            "selected_branches: {route: shopping}\n    branch_distributions: {rout: {shopping: 1.0}}",
        );
        let error = parse_authored_graph(unknown_distribution.as_bytes())
            .expect_err("a distribution for an unknown source is rejected");
        assert!(
            error.to_string().contains(
                r#"trace "t-shopping" branch_distributions key "rout" does not name a conditional edge source"#
            ),
            "the refusal names the trace and unknown distribution: {error}"
        );

        for unknown_replay in ["tool_exe", "route"] {
            let unknown_output = DOC.replace(
                "tool_exec: {raw_results:",
                &format!("{unknown_replay}: {{raw_results:"),
            );
            let error = parse_authored_graph(unknown_output.as_bytes())
                .expect_err("recorded outputs must name a replay node");
            assert!(
                error.to_string().contains(&format!(
                    r#"trace "t-shopping" replay_outputs key "{unknown_replay}" does not name a replay node"#
                )),
                "the refusal names the trace and unknown replay node: {error}"
            );
        }

        parse_authored_graph(DOC.as_bytes())
            .expect("a document with valid trace references converts");
    }

    #[test]
    fn static_vs_conditional_edge_discrimination() {
        let doc = parse_authored_graph(DOC.as_bytes()).unwrap();
        assert!(matches!(&doc.graph.edges[0], AuthoredEdge::Static(e) if e.target == "route"));
        let AuthoredEdge::Conditional(cond) = &doc.graph.edges[1] else {
            panic!("second edge must be conditional");
        };
        assert_eq!(cond.source, "route");
        assert_eq!(cond.branches["shopping"], BranchTargets::One("plan".into()));
        assert_eq!(
            cond.branches["non_shopping"],
            BranchTargets::One("END".into())
        );
    }

    #[test]
    fn rejects_unknown_top_level_field() {
        let bad = format!("{DOC}\nforeign: true\n");
        let err = parse_authored_graph(bad.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("foreign") || err.to_string().contains("unknown"));
    }

    #[test]
    fn rejects_unknown_node_field() {
        let bad = DOC.replace("streaming: false", "streaming: false\n      bogus_field: 1");
        let err = parse_authored_graph(bad.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("bogus_field") || err.to_string().contains("unknown"));
    }

    #[test]
    fn rejects_unknown_llm_input_field() {
        let bad = DOC.replace(
            "output: intent",
            "output: intent\n      inputs: [{channel: messages, count: 1, typo: true}]",
        );
        let err = parse_authored_graph(bad.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("typo") || err.to_string().contains("unknown"));
    }

    #[test]
    fn rejects_non_all_llm_input_count_words() {
        let bad = DOC.replace(
            "output: intent",
            "output: intent\n      inputs: [{channel: messages, count: any}]",
        );
        let err = parse_authored_graph(bad.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("all"));
    }

    #[test]
    fn rejects_negative_llm_input_counts() {
        let bad = DOC.replace(
            "output: intent",
            "output: intent\n      inputs: [{channel: messages, count: -1}]",
        );
        let err = parse_authored_graph(bad.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("non-negative"));
    }

    #[test]
    fn rejects_explicit_null_llm_input_count() {
        let bad = DOC.replace(
            "output: intent",
            "output: intent\n      inputs: [{channel: messages, count: null}]",
        );
        assert!(parse_authored_graph(bad.as_bytes()).is_err());
    }

    #[test]
    fn defaults_an_absent_llm_input_count_to_one() {
        let source = DOC.replace(
            "output: intent",
            "output: intent\n      inputs: [{channel: messages}]",
        );
        let doc = parse_authored_graph(source.as_bytes()).expect("absent count is valid");
        let AuthoredNode::Llm(route) = &doc.graph.nodes["route"] else {
            panic!("route must be an llm node")
        };
        assert_eq!(route.inputs[0].count.as_int(), Some(1));
    }

    #[test]
    fn rejects_replay_inputs_instead_of_dropping_them() {
        let bad = DOC.replace(
            "outputs: [raw_results, brand_cands]",
            "outputs: [raw_results, brand_cands]\n      inputs: [{channel: messages, count: 1}]",
        );
        let err = parse_authored_graph(bad.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("replay") && err.to_string().contains("inputs"));
    }

    #[test]
    fn rejects_empty_replay_inputs_instead_of_treating_them_as_absent() {
        let bad = DOC.replace(
            "outputs: [raw_results, brand_cands]",
            "outputs: [raw_results, brand_cands]\n      inputs: []",
        );
        let err = parse_authored_graph(bad.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("replay") && err.to_string().contains("inputs"));
    }

    #[test]
    fn rejects_empty_or_whitespace_dedicated_llm_endpoints_at_decode() {
        for endpoint in ["", " ", "\t"] {
            let spelling = serde_json::to_string(endpoint).unwrap();
            let source = DOC.replace(
                "output: intent",
                &format!("output: intent\n      endpoint: {spelling}"),
            );
            let error = parse_authored_graph(source.as_bytes()).expect_err("empty endpoint");
            let message = error.to_string();
            assert!(message.contains("endpoint must not be empty"), "{message}");
            assert!(message.contains("\"route\""), "{message}");
        }
    }

    #[test]
    fn rejects_llm_node_with_replay_fields() {
        let bad = DOC.replace("output: intent", "output: intent\n      duration_ms: 5");
        let err = parse_authored_graph(bad.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("duration_ms"));
    }

    #[test]
    fn terminal_for_user_rejects_null_on_both_node_kinds() {
        for source in [
            DOC.replace(
                "output: intent",
                "output: intent\n      terminal_for_user: null",
            ),
            DOC.replace(
                "duration_ms: 80",
                "duration_ms: 80\n      terminal_for_user: null",
            ),
        ] {
            assert!(parse_authored_graph(source.as_bytes()).is_err());
        }
    }

    #[test]
    fn an_explicit_false_terminal_for_user_decodes_on_llm() {
        let source = DOC.replace(
            "output: intent",
            "output: intent\n      terminal_for_user: false",
        );
        let document = parse_authored_graph(source.as_bytes()).expect("false is a bool");
        let AuthoredNode::Llm(node) = &document.graph.nodes["route"] else {
            panic!("route is an llm node")
        };
        assert!(!node.terminal_for_user);
    }

    #[test]
    fn replay_output_shape_errors_precede_stray_llm_fields() {
        for (replacement, expected) in [
            ("streaming: false", "missing `outputs`"),
            (
                "outputs: []\n      streaming: false",
                "declares no output channels",
            ),
        ] {
            let source = DOC.replace("outputs: [raw_results, brand_cands]", replacement);
            let error = parse_authored_graph(source.as_bytes()).expect_err("invalid replay shape");
            assert!(error.to_string().contains(expected), "{error}");
            assert!(!error.to_string().contains("llm-only"), "{error}");
        }
    }

    #[test]
    fn null_optional_replay_llm_fields_read_as_absent() {
        for field in ["streaming", "endpoint", "max_tokens"] {
            let source = DOC.replace(
                "duration_ms: 80",
                &format!("duration_ms: 80\n      {field}: null"),
            );
            parse_authored_graph(source.as_bytes()).expect("optional null reads as absent");
        }
    }

    #[test]
    fn rejects_replay_node_with_llm_only_fields() {
        // The `llm` arm refuses replay-only fields (`outputs`, `duration_ms`);
        // the `replay` arm must symmetrically refuse the fields only a
        // dispatching LLM node consumes. Otherwise a replay node silently drops
        // them and the author believes they took effect on a node that never
        // dispatches.
        for (field, value) in [
            ("streaming", "false"),
            ("endpoint", "rankings"),
            ("max_tokens", "128"),
            ("terminal_for_user", "true"),
            ("terminal_for_user", "false"),
        ] {
            let bad = DOC.replace(
                "duration_ms: 80",
                &format!("duration_ms: 80\n      {field}: {value}"),
            );
            let error = parse_authored_graph(bad.as_bytes())
                .expect_err("a replay node must not accept llm-only fields");
            assert!(
                error.to_string().contains("\"tool_exec\"")
                    && error.to_string().contains("replay")
                    && error.to_string().contains(field),
                "the diagnostic names the offending field {field}: {error}"
            );
        }
    }

    #[test]
    fn json_and_yaml_parse_identically() {
        let yaml_doc = parse_authored_graph(DOC.as_bytes()).unwrap();
        // Re-encode the YAML-decoded doc's source as JSON and confirm it decodes
        // to an equal document (YAML is a JSON superset through serde_yaml).
        let json = serde_json::json!({
            "graph": {
                "state": {
                    "messages": {"type": "messages", "reducer": "add_messages"},
                    "intent": {"type": "text"},
                    "raw_results": {"type": "json"}
                },
                "nodes": {
                    "route": {
                        "node_type": "llm",
                        "prompt": [{"role": "system", "content": "Classify intent."}, "@messages"],
                        "output": "intent",
                        "streaming": false
                    },
                    "tool_exec": {
                        "node_type": "replay",
                        "outputs": ["raw_results", "brand_cands"],
                        "duration_ms": 80
                    }
                },
                "edges": [
                    {"source": "START", "target": "route"},
                    {"source": "route", "branches": {"shopping": "plan", "non_shopping": "END"}}
                ]
            },
            "traces": [
                {
                    "id": "t-shopping",
                    "selected_branches": {"route": "shopping"},
                    "initial_state": {"query_text": "find cheaper"},
                    "replay_outputs": {"tool_exec": {"raw_results": [], "brand_cands": "Nike, Adidas"}}
                }
            ]
        });
        let json_bytes = serde_json::to_vec(&json).unwrap();
        let json_doc = parse_authored_graph(&json_bytes).unwrap();
        assert_eq!(yaml_doc, json_doc);
    }

    #[test]
    fn rejects_executor_reserved_node_metadata() {
        for key in aiperf_core::model::graph::model::RESERVED_EXECUTOR_METADATA_KEYS {
            let llm_source = format!(
                "graph:\n  nodes:\n    n:\n      prompt: [x]\n      output: out\n      metadata: {{{key}: 1}}\n"
            );
            let error = parse_authored_graph(llm_source.as_bytes())
                .expect_err("reserved key on an llm node");
            assert_eq!(
                error.to_string(),
                format!("node \"n\" metadata key {key:?} is reserved for executor use")
            );

            let replay_source = format!(
                "graph:\n  nodes:\n    r:\n      node_type: replay\n      outputs: [out]\n      metadata: {{{key}: 1}}\n"
            );
            let error = parse_authored_graph(replay_source.as_bytes())
                .expect_err("reserved key on a replay node");
            assert_eq!(
                error.to_string(),
                format!("node \"r\" metadata key {key:?} is reserved for executor use")
            );
        }
    }

    #[test]
    fn accepts_ordinary_node_metadata() {
        let doc = parse_authored_graph(
            b"graph:\n  nodes:\n    n:\n      prompt: [x]\n      output: out\n      metadata: {team: search, attempt: 2}\n",
        )
        .expect("ordinary metadata");
        let AuthoredNode::Llm(node) = doc.graph.nodes.get("n").expect("node n") else {
            panic!("node n is not an llm node");
        };
        assert_eq!(node.metadata.get("team"), Some(&Value::from("search")));
        assert_eq!(node.metadata.get("attempt"), Some(&Value::from(2)));
    }

    #[test]
    fn rejects_positional_sequence_prompt_message() {
        // Only a scalar or a `{role, content}` map is an authored prompt item;
        // a YAML sequence does not decode as the `Message { role, content }`
        // struct variant.
        let source = "graph:\n  nodes:\n    n:\n      prompt:\n        - [system, \"hi\"]\n      output: out\n";
        let error = parse_authored_graph(source.as_bytes())
            .expect_err("a positional sequence is not an authored prompt item");
        assert!(
            error
                .to_string()
                .contains("expected a prompt string or a {role, content} message"),
            "{error}"
        );
    }

    #[test]
    fn accepts_integer_map_keys_in_prompt_message_like_base() {
        // The base decoder's untagged enum read integer map keys as positional
        // struct field indices (0 = role, 1 = content, others ignored), so these
        // documents are valid authored input and must keep loading.
        let source = "graph:\n  nodes:\n    n:\n      prompt:\n        - {0: system, 1: \"hi\"}\n      output: out\n";
        let doc = parse_authored_graph(source.as_bytes()).expect("integer map keys are authored");
        let AuthoredNode::Llm(node) = &doc.graph.nodes["n"] else {
            panic!("node n must be an llm node");
        };
        assert_eq!(
            node.prompt,
            vec![PromptGrammarItem::Message {
                role: "system".into(),
                content: vec![MessagePart::Text("hi".into())],
            }]
        );

        // An unknown index is ignored, as the derived struct field visitor did.
        let source = "graph:\n  nodes:\n    n:\n      prompt:\n        - {1: [hi, \"@messages\"], 0: user, 2: ignored}\n      output: out\n";
        let doc = parse_authored_graph(source.as_bytes()).expect("extra indices are ignored");
        let AuthoredNode::Llm(node) = &doc.graph.nodes["n"] else {
            panic!("node n must be an llm node");
        };
        assert_eq!(
            node.prompt,
            vec![PromptGrammarItem::Message {
                role: "user".into(),
                content: vec![
                    MessagePart::Text("hi".into()),
                    MessagePart::ChannelRef("messages".into()),
                ],
            }]
        );
    }

    #[test]
    fn rejects_a_non_string_role_scalar() {
        // `next_value::<String>` went through serde_yaml's `deserialize_str`,
        // which accepts the text of any scalar, so `role: 123` loaded as "123".
        let source = "graph:\n  nodes: {n: {prompt: [{role: 123, content: hi}], output: out}}\n  edges: [{source: START, target: n}]\n";
        let error =
            parse_authored_graph(source.as_bytes()).expect_err("a numeric role is not a string");
        assert!(error.to_string().contains("string"), "{error}");
    }

    #[test]
    fn rejects_a_non_string_content_part() {
        // The same leniency applied to each part of a content list, so
        // `content: [hi, 42]` loaded as ["hi", "42"].
        let source = "graph:\n  nodes: {n: {prompt: [{role: user, content: [hi, 42]}], output: out}}\n  edges: [{source: START, target: n}]\n";
        let error = parse_authored_graph(source.as_bytes())
            .expect_err("a numeric content part is not a string");
        assert!(error.to_string().contains("string"), "{error}");
    }

    #[test]
    fn rejects_invalid_branch_weights_at_conversion() {
        // Branch weights are checked where the document is converted, next to the
        // edge's timing values, not only when a trace samples them: an edge every
        // trace pins never reaches the sampler, so a NaN or negative weight on it
        // would otherwise validate and run, and removing one pin later would turn
        // the same document into a refusal.
        for (weights, expected) in [
            ("{go: .nan, stop: 1}", "must all be finite"),
            ("{go: .inf, stop: 1}", "must all be finite"),
            ("{go: -.inf, stop: 1}", "must all be finite"),
            ("{go: -1, stop: 1}", "must be non-negative"),
        ] {
            // An edge every trace pins: the sampler never runs for it.
            let pinned = format!(
                "graph:\n  nodes: {{n: {{prompt: [x], output: out}}, m: {{prompt: [x], output: out}}}}\n  edges:\n    - {{source: START, branches: {{go: n, stop: m}}, branch_weights: {weights}}}\ntraces:\n  - {{id: t, selected_branches: {{START: go}}}}\n"
            );
            let error = parse_authored_graph(pinned.as_bytes())
                .expect_err("invalid weights are refused even when every trace pins the edge");
            assert!(error.to_string().contains(expected), "{weights}: {error}");

            // A per-trace distribution for an edge no trace samples.
            let unsampled = format!(
                "graph:\n  nodes: {{n: {{prompt: [x], output: out}}, m: {{prompt: [x], output: out}}}}\n  edges:\n    - {{source: START, branches: {{go: n, stop: m}}}}\ntraces:\n  - {{id: t, selected_branches: {{START: go}}, branch_distributions: {{START: {weights}}}}}\n"
            );
            let error = parse_authored_graph(unsampled.as_bytes())
                .expect_err("invalid weights are refused even in a distribution no trace samples");
            assert!(error.to_string().contains(expected), "{weights}: {error}");
        }
    }

    #[test]
    fn rejects_unknown_weight_keys_at_conversion_and_names_the_trace() {
        let static_weights = "graph:\n  nodes: {n: {prompt: [x], output: out}, m: {prompt: [x], output: out}}\n  edges:\n    - {source: START, branches: {go: n, stop: m}, branch_weights: {go: 1, extra: 1}}\ntraces:\n  - {id: t, selected_branches: {START: go}}\n";
        let error = parse_authored_graph(static_weights.as_bytes())
            .expect_err("an unknown static weight key is rejected before any RNG draw");
        assert!(
            error.to_string().contains("unknown branch key \"extra\""),
            "{error}"
        );

        let distribution = "graph:\n  nodes: {n: {prompt: [x], output: out}, m: {prompt: [x], output: out}}\n  edges:\n    - {source: START, branches: {go: n, stop: m}}\ntraces:\n  - {id: t, selected_branches: {START: go}, branch_distributions: {START: {go: 1, extra: 1}}}\n";
        let error = parse_authored_graph(distribution.as_bytes())
            .expect_err("an unknown distribution weight key is rejected");
        assert!(
            error.to_string().contains(
                r#"trace "t" branch weights for source "START" contain unknown branch key "extra""#
            ),
            "the refusal names the trace, source, and unknown key: {error}"
        );
    }

    #[test]
    fn valid_empty_and_partial_branch_weight_maps_still_convert() {
        let source = "graph:\n  nodes: {n: {prompt: [x], output: out}, m: {prompt: [x], output: out}}\n  edges:\n    - {source: START, branches: {go: n, stop: m}, branch_weights: {go: 0.0, stop: 2.5}}\ntraces:\n  - id: t\n    branch_distributions: {START: {go: 1, stop: 0}}\n  - id: u\n    selected_branches: {START: stop}\n";
        let doc = parse_authored_graph(source.as_bytes())
            .expect("finite non-negative weights with declared branch keys convert");
        assert_eq!(doc.graph.edges.len(), 1);

        // Omission disables a branch just like an explicit zero. An empty map
        // declares nothing, so a pin can resolve the edge without sampling it.
        for weights in ["{go: 1}", "{}"] {
            let static_weights = format!(
                "graph:\n  nodes: {{n: {{prompt: [x], output: out}}, m: {{prompt: [x], output: out}}}}\n  edges:\n    - {{source: START, branches: {{go: n, stop: m}}, branch_weights: {weights}}}\ntraces:\n  - {{id: t, selected_branches: {{START: go}}}}\n"
            );
            let doc = parse_authored_graph(static_weights.as_bytes())
                .expect("a partial or empty static weight map converts");
            assert_eq!(doc.graph.edges.len(), 1, "{weights}");

            let distribution = format!(
                "graph:\n  nodes: {{n: {{prompt: [x], output: out}}, m: {{prompt: [x], output: out}}}}\n  edges:\n    - {{source: START, branches: {{go: n, stop: m}}}}\ntraces:\n  - {{id: t, selected_branches: {{START: go}}, branch_distributions: {{START: {weights}}}}}\n"
            );
            let doc = parse_authored_graph(distribution.as_bytes())
                .expect("a partial or empty distribution converts behind a pin");
            assert_eq!(doc.graph.edges.len(), 1, "{weights}");
        }
    }

    #[test]
    fn llm_node_max_tokens_is_bounded_like_the_dag_jsonl_sibling() {
        // `dag_jsonl` refuses a zero `max_tokens` by name and decodes it as a
        // `u32`; this format bounds it the same way rather than accepting any
        // `usize`. Nothing else floors a zero on this path — it would be carried
        // through as a zero-token completion budget that asks for no output —
        // and a huge value would run the simulator for a proportional number of
        // virtual steps with no diagnostic.
        let node = |max_tokens: &str| {
            format!(
                "graph:\n  nodes: {{n: {{prompt: [x], output: out, max_tokens: {max_tokens}}}}}\n  edges:\n    - {{source: START, target: n}}\ntraces: [{{id: t}}]\n"
            )
        };

        let error =
            parse_authored_graph(node("0").as_bytes()).expect_err("a zero max_tokens is refused");
        assert!(
            error
                .to_string()
                .contains(r#"llm node "n" max_tokens must be positive"#),
            "the refusal names the node: {error}"
        );

        let error = parse_authored_graph(node("4294967296").as_bytes())
            .expect_err("a max_tokens past u32::MAX is refused");
        let expected = r#"llm node "n" max_tokens (4294967296) exceeds the maximum of 4294967295"#;
        assert!(
            error.to_string().contains(expected),
            "the refusal names the node and the ceiling: {error}"
        );

        // The refusal is narrow: the u32 ceiling itself and every ordinary
        // budget still convert.
        for accepted in ["1", "128", "4294967295"] {
            let doc = parse_authored_graph(node(accepted).as_bytes())
                .unwrap_or_else(|error| panic!("{accepted} must convert: {error}"));
            let Some(AuthoredNode::Llm(llm)) = doc.graph.nodes.get("n") else {
                panic!("{accepted}: node n is an llm node");
            };
            assert_eq!(llm.max_tokens, accepted.parse::<usize>().ok(), "{accepted}");
        }
    }

    #[test]
    fn rejects_branch_weights_on_a_static_edge() {
        // A static edge has no branches, so a weight map on it names nothing to
        // sample. It is refused rather than dropped without a trace, because a
        // dropped map would also skip the conversion-time weight contract:
        // `{go: .nan}` would validate because the map is discarded before
        // `validate_branch_weights` could see it, so the document's validity
        // would depend on whether some trace happened to sample an edge that has
        // no branches to sample. The `target` + `branches` refusal is its sibling.
        for weights in ["{go: 1}", "{go: .nan}", "{go: -1}", "{}"] {
            let source = format!(
                "graph:\n  nodes: {{n: {{prompt: [x], output: out}}}}\n  edges:\n    - {{source: START, target: n, branch_weights: {weights}}}\ntraces: [{{id: t}}]\n"
            );
            let error = parse_authored_graph(source.as_bytes())
                .expect_err("a static edge cannot carry branch_weights");
            assert!(
                error
                    .to_string()
                    .contains("sets `branch_weights` without `branches`"),
                "{weights}: {error}"
            );
        }

        // The refusal is narrow: a conditional edge keeps its weights.
        let conditional = "graph:\n  nodes: {n: {prompt: [x], output: out}}\n  edges:\n    - {source: START, branches: {go: n}, branch_weights: {go: 1}}\ntraces: [{id: t, selected_branches: {START: go}}]\n";
        let doc = parse_authored_graph(conditional.as_bytes())
            .expect("a conditional edge still accepts its weights");
        assert_eq!(doc.graph.edges.len(), 1);
    }
}
