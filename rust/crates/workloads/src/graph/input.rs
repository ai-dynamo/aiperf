// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical direct authored-workload compilation for graph.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::error::Error;
use std::fmt::{self, Display};
use std::sync::Arc;

use crate::dataset::graph_input_config::GraphInputConfig;
use crate::dataset::loader::{comma_grouped, comma_grouped_f1};
use crate::dataset::model::{
    ConversationBranchMode, ConversationContextMode, DispatchTiming, PrerequisiteKind,
};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::graph::input::GraphInputMetadata;
use aiperf_core::model::graph::model::{GraphTracePlan, GraphTraceProgram};
use aiperf_core::model::graph::segment::compile_message_array;
use aiperf_core::model::graph::validate::{find_graph_cycle, graph_cycle_message};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use bytes::Bytes;

use crate::graph::dag_source::{
    DagJsonlProgram, dag_jsonl_turn_token_counts, load_dag_jsonl_program,
};
use crate::graph::lowering::{
    CatalogBranch, CatalogConversation, CatalogPrerequisite, CatalogTurn, GraphCatalog,
    lower_catalog,
};

/// Whether an unauthored source whose first record is `value` resolves to
/// `dag_jsonl`: the structural probe ([`can_detect_dag_jsonl`]) with no
/// first-record `type` hint naming another format. The request-cap autofill
/// and the fixed-schedule timing probe share this rule, which matches how
/// format resolution honours such a hint.
#[must_use]
pub fn detects_dag_jsonl_record(value: &serde_json::Value) -> bool {
    value
        .get("type")
        .and_then(serde_json::Value::as_str)
        .is_none_or(|hint| hint == "dag_jsonl")
        && can_detect_dag_jsonl(value)
}

/// Recognize an authored DAG row using the oracle's structural probe for
/// ordinary conversations. Request-free orchestrators are a deliberate native
/// extension: their timing lives on lowered children, so they need a valid
/// spawn program instead of a nonempty `turns` array.
#[must_use]
pub fn can_detect_dag_jsonl(value: &serde_json::Value) -> bool {
    if !value
        .get("session_id")
        .is_some_and(serde_json::Value::is_string)
    {
        return false;
    }
    // Request-free orchestrators carry timing on their lowered children, not
    // an authored turns array. Require the fields that define their spawn
    // program so an arbitrary object with `orchestrator: true` cannot match.
    if value
        .get("orchestrator")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
    {
        return value.get("spawns").is_some_and(serde_json::Value::is_array)
            || value.get("rounds").is_some();
    }
    let Some(turns) = value.get("turns").and_then(serde_json::Value::as_array) else {
        return false;
    };
    for turn in turns {
        let Some(turn) = turn.as_object() else {
            return false;
        };
        if turn
            .get("messages")
            .is_some_and(serde_json::Value::is_array)
            || turn.contains_key("forks")
            || turn.contains_key("spawns")
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod detection_tests {
    use super::can_detect_dag_jsonl;
    use serde_json::json;

    #[test]
    fn graph_autodetection_dag_matches_ordered_structural_predicate() {
        for row in [
            json!({"session_id":"s", "turns":[{"messages":[]}]}),
            json!({"session_id":"s", "turns":[{"forks":null}]}),
            json!({"session_id":"s", "turns":[{"spawns":false}, null]}),
            json!({"session_id":"root", "orchestrator":true, "spawns":["child"]}),
            json!({"session_id":"root", "orchestrator":true, "rounds":1}),
        ] {
            assert!(can_detect_dag_jsonl(&row), "{row}");
        }
        for row in [
            json!({}),
            json!({"session_id":1,"turns":[{"messages":[]}]}),
            json!({"session_id":"s","turns":[]}),
            json!({"session_id":"s","turns":[null,{"messages":[]}]}),
            json!({"session_id":"s","turns":[{"messages":"not-array"}]}),
            json!({"session_id":"root","orchestrator":false,"spawns":["child"]}),
            json!({"session_id":"root","orchestrator":true}),
        ] {
            assert!(!can_detect_dag_jsonl(&row), "{row}");
        }
    }
}

/// Validate the `dag_jsonl` loader options and return the authored
/// `inter_turn_delay_cap_seconds` in milliseconds.
///
/// The cap is the only loader option a `dag_jsonl` compiler reads; any other
/// option fails closed rather than being silently dropped.
pub fn dag_jsonl_delay_cap_ms(
    options: &serde_json::Map<String, serde_json::Value>,
) -> Result<Option<f64>, GraphInputError> {
    for name in options.keys() {
        if name != "inter_turn_delay_cap_seconds" {
            return Err(GraphInputError(format!(
                "dag_jsonl graph input does not support loader option {name:?}"
            )));
        }
    }
    options
        .get("inter_turn_delay_cap_seconds")
        .map(|value| {
            value
                .as_f64()
                .filter(|value| value.is_finite() && *value >= 0.0)
                .map(|seconds| seconds * 1000.0)
                .ok_or_else(|| {
                    GraphInputError(
                        "inter_turn_delay_cap_seconds must be finite and non-negative".into(),
                    )
                })
        })
        .transpose()
}

/// Parse, validate, intern, and lower one complete `dag_jsonl` source.
pub async fn compile_dag_jsonl_input(
    config: GraphInputConfig,
    tokenizer: &dyn TextTokenizer,
) -> Result<GraphInputBundle, GraphInputError> {
    let delay_cap_ms = dag_jsonl_delay_cap_ms(&config.load.options)?;
    let program = load_dag_jsonl_program(&config.load)
        .await
        .map_err(|error| {
            GraphInputError(format!(
                "{}: {}",
                config.load.source.redacted_label(),
                rendered_error_chain(&error)
            ))
        })?;
    let mut catalog = catalog_from_program(program, delay_cap_ms, tokenizer)?;
    if config.root_limit == Some(0) {
        return Err(GraphInputError(
            "graph root_limit must be positive when configured".into(),
        ));
    }
    if let Some(limit) = config.root_limit {
        // Keep the complete child catalog but avoid compiling GraphRecords
        // for authored roots that cannot be selected by this run.
        catalog.roots.truncate(limit);
    }
    let mut lowered =
        lower_catalog(&catalog).map_err(|error| GraphInputError(error.to_string()))?;
    // `lower_catalog` emits exactly one trace per root graph, and every trace
    // names its graph. Move each graph into its trace instead of cloning the
    // whole topology (nodes, metadata maps, edges, channel state) once per
    // root; the source `ParsedGraph` is discarded immediately after this.
    let mut graphs = std::mem::take(&mut lowered.parsed.graphs);
    let programs = std::mem::take(&mut lowered.parsed.traces)
        .into_iter()
        .map(|trace| {
            let graph = match trace.graph_ref.as_deref() {
                Some(reference) => graphs.remove(reference).unwrap_or_else(|| {
                    // Unreachable from `lower_catalog`; keep the documented
                    // fallback for a named reference that resolves to nothing.
                    tracing::warn!(
                        graph_ref = %reference,
                        "unknown graph_ref; falling back to top-level graph"
                    );
                    std::mem::take(&mut lowered.parsed.graph)
                }),
                None => std::mem::take(&mut lowered.parsed.graph),
            };
            GraphTraceProgram::static_graph(GraphTracePlan {
                graph,
                trace,
                arrival_offset_ns: None,
            })
        })
        .collect::<Vec<_>>();
    let metadata = GraphInputMetadata {
        format: "dag_jsonl".to_string(),
        root_count: programs.len(),
        node_count: programs
            .iter()
            .map(|program| program.profiling.graph.llm_node_count())
            .sum(),
        warning_facts: Vec::new(),
    };
    // Start the tokenizer's one-time encode-path preparation after the load,
    // mirroring the dataset builders: this load's interval never pays it, and a
    // later load in the same process takes the linear-time encode path.
    tokenizer.warm_encode_path();
    Ok(GraphInputBundle {
        programs,
        segments: lowered.segments,
        metadata,
        concurrent_windows: None,
    })
}

/// Threshold (ms) above which an *uncapped* authored delay triggers the
/// load-time warning (oracle `_delay_cap.UNCAPPED_DELAY_WARN_MS`): anything
/// longer than a minute almost certainly is not what the author meant on a
/// per-turn basis, and silently sleeping that long with no cap set is a known
/// footgun.
const UNCAPPED_DELAY_WARN_MS: f64 = 60_000.0;

/// The oracle `DelayCapTracker`'s uncapped accounting for one `dag_jsonl`
/// load. The oracle's `log_summary` emits at most one line, and only when no
/// cap is configured and at least one authored delay exceeded the threshold.
#[derive(Default)]
struct UncappedDelaySummary {
    max_observed_ms: f64,
    uncapped_huge_count: u64,
}

impl UncappedDelaySummary {
    /// Record one authored delay. The oracle counts every non-negative delay
    /// toward `max_observed_ms` and only over-threshold ones toward the
    /// warning count.
    fn observe(&mut self, delay_ms: f64) {
        if delay_ms > self.max_observed_ms {
            self.max_observed_ms = delay_ms;
        }
        if delay_ms > UNCAPPED_DELAY_WARN_MS {
            self.uncapped_huge_count += 1;
        }
    }

    /// The oracle `log_summary` uncapped branch, or `None` when no authored
    /// delay exceeded the threshold.
    fn warning(&self) -> Option<String> {
        (self.uncapped_huge_count > 0).then(|| {
            format!(
                "Authored inter-turn delay exceeds {:.0}s on {} turn(s) (max observed: {} ms). \
                 The benchmark will sleep for that long before dispatching. \
                 Pass --inter-turn-delay-cap-seconds to clamp, or fix the authored delay.",
                UNCAPPED_DELAY_WARN_MS / 1000.0,
                comma_grouped(self.uncapped_huge_count),
                comma_grouped_f1(self.max_observed_ms),
            )
        })
    }
}

/// One turn's authored `(input tokens excluding tools, tool tokens)`, or the
/// rendered counting failure.
pub type DagJsonlTurnTokenCount = Result<(Option<u64>, u64), String>;

/// Authored `(input tokens excluding tools, tool tokens)` for every turn of a
/// validated `dag_jsonl` program, indexed `[conversation][turn]` in authored
/// order.
///
/// Token counting is the dominant cost of a text-bearing authored corpus, so
/// the whole source is counted across the available cores. Each count is a
/// pure function of the authored wire and results stay in authored order, so
/// callers that raise the first error see the same diagnostic a sequential
/// count would report.
pub fn dag_jsonl_program_token_counts(
    program: &DagJsonlProgram,
    tokenizer: &dyn TextTokenizer,
) -> Vec<Vec<DagJsonlTurnTokenCount>> {
    let conversations = &program.conversations;
    let workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(conversations.len().max(1));
    let chunk = conversations.len().div_ceil(workers).max(1);
    let mut counts = Vec::with_capacity(conversations.len());
    std::thread::scope(|scope| {
        let handles = conversations
            .chunks(chunk)
            .map(|slice| {
                scope.spawn(move || {
                    slice
                        .iter()
                        .map(|conversation| {
                            conversation
                                .turns
                                .iter()
                                .map(|turn| {
                                    if turn.no_request.is_some() {
                                        return Ok((Some(0), 0));
                                    }
                                    dag_jsonl_turn_token_counts(
                                        &turn.messages,
                                        turn.tools.as_deref(),
                                        tokenizer,
                                    )
                                    .map_err(|error| error.to_string())
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>();
        for handle in handles {
            // A worker only panics on an internal bug; re-raise its own panic
            // rather than silently dropping that chunk's counts.
            counts.extend(
                handle
                    .join()
                    .unwrap_or_else(|payload| std::panic::resume_unwind(payload)),
            );
        }
    });
    counts
}

pub(crate) fn catalog_from_program(
    program: DagJsonlProgram,
    delay_cap_ms: Option<f64>,
    tokenizer: &dyn TextTokenizer,
) -> Result<GraphCatalog, GraphInputError> {
    validate_dag_jsonl_topology(&program)?;
    let referenced = program
        .conversations
        .iter()
        .flat_map(|conversation| {
            conversation.pre_session_spawns.iter().cloned().chain(
                conversation.turns.iter().flat_map(|turn| {
                    turn.forks.iter().map(|fork| fork.child.clone()).chain(
                        turn.spawns
                            .iter()
                            .flat_map(|spawn| spawn.children.iter().cloned()),
                    )
                }),
            )
        })
        .collect::<HashSet<_>>();
    let roots = program
        .conversations
        .iter()
        .filter(|conversation| !referenced.contains(&conversation.session_id))
        .map(|conversation| conversation.session_id.clone())
        .collect::<Vec<_>>();
    if roots.is_empty() {
        return Err(GraphInputError(
            "dag_jsonl source contains no unreferenced root conversations".into(),
        ));
    }

    let mut store = LayeredSegmentBuilder::new();
    let mut conversations = HashMap::with_capacity(program.conversations.len());
    // The oracle's `DelayCapTracker` is built per load and its `log_summary`
    // runs once after every conversation is converted, so the uncapped-huge
    // accounting spans the whole source rather than one conversation.
    let mut uncapped_delay = UncappedDelaySummary::default();
    // Token counting is the dominant cost of a text-bearing authored corpus:
    // every turn's messages and tools are encoded, and the sequential lowering
    // loop below would encode them one core at a time. Count the whole source
    // across the available cores first, then consume the counts in authored
    // order. The count is a pure function of the authored wire, and the results
    // are re-raised in authored order below, so this changes only how many
    // cores encode — never the counts, the lowering order, or which diagnostic
    // a bad source reports first. Contiguous chunks are joined in order, so the
    // returned counts stay aligned with `program.conversations`.
    let turn_token_counts = dag_jsonl_program_token_counts(&program, tokenizer);
    for (conversation_index, conversation) in program.conversations.into_iter().enumerate() {
        let id = conversation.session_id;
        let context_mode = conversation
            .context_mode
            .unwrap_or(ConversationContextMode::DeltasWithoutResponses);
        let mut branches = Vec::new();
        let mut turns = Vec::with_capacity(conversation.turns.len());
        let mut pending = vec![Vec::<CatalogPrerequisite>::new(); conversation.turns.len()];
        for (turn_index, authored) in conversation.turns.into_iter().enumerate() {
            let (input_tokens, tool_tokens) = *turn_token_counts[conversation_index][turn_index]
                .as_ref()
                .map_err(|error| GraphInputError(error.clone()))?;
            let (raw_messages, messages) = if authored.no_request.is_some() {
                (None, Vec::new())
            } else {
                let raw_messages = store
                    .intern_raw(authored.messages.clone())
                    .map_err(|error| GraphInputError(error.to_string()))?;
                let messages = compile_message_array(&mut store, raw_messages)
                    .map_err(|error| GraphInputError(error.to_string()))?;
                (Some(raw_messages), messages)
            };
            let tools = intern_optional(&mut store, authored.tools)?;
            let raw_system = intern_optional(&mut store, authored.raw_system)?;
            let extra_body = intern_optional(&mut store, authored.extra)?;
            let extra_headers = intern_optional(&mut store, authored.extra_headers)?;
            let request_parameters = intern_optional(&mut store, authored.request_parameters)?;
            let mixed = !authored.forks.is_empty() && !authored.spawns.is_empty();
            let split_forks = authored.forks.iter().any(|fork| fork.background)
                && authored.forks.iter().any(|fork| !fork.background);
            let mut branch_ids = Vec::new();
            for (background, suffix) in [(false, "fork"), (true, "bg_fork")] {
                let children = authored
                    .forks
                    .iter()
                    .filter(|fork| fork.background == background)
                    .map(|fork| fork.child.clone())
                    .collect::<Vec<_>>();
                if children.is_empty() {
                    continue;
                }
                let branch_id =
                    dag_jsonl_branch_id(&id, turn_index, (mixed || split_forks).then_some(suffix));
                branch_ids.push(branch_id.clone());
                branches.push(CatalogBranch {
                    id: branch_id,
                    children,
                    mode: ConversationBranchMode::Fork,
                    dispatch_timing: DispatchTiming::Post,
                    background,
                });
            }
            let spawn_count = authored.spawns.len();
            for (group_index, spawn) in authored.spawns.into_iter().enumerate() {
                let suffix = (mixed || spawn_count > 1).then(|| {
                    if group_index == 0 {
                        "spawn".to_string()
                    } else {
                        format!("spawn{group_index}")
                    }
                });
                let branch_id = dag_jsonl_branch_id(&id, turn_index, suffix.as_deref());
                branch_ids.push(branch_id.clone());
                branches.push(CatalogBranch {
                    id: branch_id.clone(),
                    children: spawn.children,
                    mode: ConversationBranchMode::Spawn,
                    dispatch_timing: DispatchTiming::Post,
                    background: false,
                });
                let join_at = spawn.join_at.unwrap_or(turn_index + 1);
                if join_at < pending.len() {
                    pending[join_at].push(CatalogPrerequisite {
                        kind: PrerequisiteKind::SpawnJoin,
                        branch_id: Some(branch_id),
                        child_ids: Vec::new(),
                    });
                }
            }
            // The oracle's tracker only counts uncapped-huge delays when no
            // cap is configured; a configured cap clamps instead, and the
            // oracle then emits its `Capped …` info summary, which this path
            // does not yet carry.
            if delay_cap_ms.is_none() {
                uncapped_delay.observe(authored.delay_ms);
            }
            let mut no_request = authored.no_request;
            if let Some(control) = &mut no_request
                && let Some(spec) = &mut control.think_time
            {
                if let Some(cap) = delay_cap_ms {
                    // The oracle clamps the stamped (fixed / median) delay and
                    // folds the cap into the sampled bounds, defaulting the
                    // upper bound to the cap when none is authored, so no
                    // sampled draw can exceed it.
                    spec.median_ms = spec.median_ms.min(cap);
                    spec.min_ms = spec.min_ms.map(|value| value.min(cap));
                    spec.max_ms = Some(spec.max_ms.map_or(cap, |value| value.min(cap)));
                } else {
                    // The oracle's delay tracker observes the stamped round
                    // median, not the optional sampled-distribution clamps.
                    uncapped_delay.observe(spec.median_ms);
                }
            }
            turns.push(CatalogTurn {
                no_request,
                messages,
                raw_messages,
                raw_payload: false,
                content: Vec::new(),
                role: None,
                model: authored.model,
                endpoint: authored.endpoint,
                streaming: authored.streaming,
                max_tokens: authored.max_tokens,
                input_tokens,
                tool_tokens,
                timestamp_ms: None,
                recorded_timestamp_ms: authored.timestamp_ms,
                delay_ms: Some(
                    delay_cap_ms.map_or(authored.delay_ms, |cap| authored.delay_ms.min(cap)),
                ),
                tools,
                raw_system,
                extra_body,
                extra_headers,
                request_parameters,
                branch_ids,
                prerequisites: std::mem::take(&mut pending[turn_index]),
            });
        }
        if !conversation.pre_session_spawns.is_empty() {
            let branch_id = format!("{id}:pre");
            turns[0].branch_ids.push(branch_id.clone());
            branches.push(CatalogBranch {
                id: branch_id,
                children: conversation.pre_session_spawns,
                mode: ConversationBranchMode::Spawn,
                dispatch_timing: DispatchTiming::Pre,
                background: false,
            });
        }
        conversations.insert(
            id.clone(),
            CatalogConversation {
                id,
                context_mode,
                system: None,
                user_context: None,
                turns,
                branches,
            },
        );
    }
    if let Some(warning) = uncapped_delay.warning() {
        tracing::warn!("{warning}");
    }
    Ok(GraphCatalog {
        conversations,
        roots,
        segments: Arc::new(
            store
                .freeze()
                .map_err(|error| GraphInputError(error.to_string()))?,
        ),
    })
}

#[cfg(test)]
mod compiled_message_tests {
    use super::*;
    use aiperf_core::segment_store::segment::{ContentKind, SegmentStore};

    #[test]
    fn compiles_exact_object_slices_once_and_rejects_invalid_arrays() {
        let mut store = LayeredSegmentBuilder::new();
        let wire = Bytes::from_static(
            br#"[ { "role" : "system", "content" : "S" },{"role":"user","content":"U"}]"#,
        );
        let source = store.intern_raw(wire.clone()).unwrap();
        let handles = compile_message_array(&mut store, source).unwrap();
        let wires = handles
            .iter()
            .map(|handle| {
                assert_eq!(
                    store.required_node(*handle).unwrap().kind(),
                    ContentKind::Message
                );
                store.bytes(store.view(*handle).unwrap()).unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(
            wires,
            vec![
                br#"{ "role" : "system", "content" : "S" }"#.as_slice(),
                br#"{"role":"user","content":"U"}"#.as_slice()
            ]
        );
        assert_eq!(handles, compile_message_array(&mut store, source).unwrap());
        for bytes in [b"[]".as_slice(), b"[1]", b"[{}", b"{}"] {
            let invalid = Bytes::copy_from_slice(bytes);
            let source = store.intern_raw(invalid.clone()).unwrap();
            assert!(compile_message_array(&mut store, source).is_err());
        }
    }
}

fn intern_optional(
    store: &mut LayeredSegmentBuilder,
    wire: Option<Bytes>,
) -> Result<Option<aiperf_core::model::exchange::endpoint::Handle>, GraphInputError> {
    wire.map(|wire| store.intern_raw(wire))
        .transpose()
        .map_err(|error| GraphInputError(error.to_string()))
}

/// Validate the cross-conversation topology of a parsed `dag_jsonl` program:
/// every referenced child exists, a fork child has exactly one fork parent, no
/// child is both a pre-session spawn and a fork target, the reference graph is
/// acyclic, and only a root conversation's first turn carries a system message.
pub fn validate_dag_jsonl_topology(program: &DagJsonlProgram) -> Result<(), GraphInputError> {
    let ids = program
        .conversations
        .iter()
        .map(|conversation| conversation.session_id.as_str())
        .collect::<HashSet<_>>();
    let mut edges = Vec::new();
    let mut fork_parent = HashMap::<String, String>::new();
    // A `BTreeSet`, not a `HashSet`: the refusal below names the offending
    // child, and `HashSet` iteration order is randomized per map, so a source
    // with two children that are both pre-session spawns and fork targets
    // printed a different child on each run. Sorted iteration makes the
    // diagnostic reproducible for identical input, which is the rule the
    // repository's determinism contract states for everything AIPerf emits.
    let mut pre_spawns = BTreeSet::<String>::new();
    for conversation in &program.conversations {
        let mut children = conversation.pre_session_spawns.clone();
        for child in &conversation.pre_session_spawns {
            pre_spawns.insert(child.clone());
        }
        for turn in &conversation.turns {
            for fork in &turn.forks {
                if let Some(previous) =
                    fork_parent.insert(fork.child.clone(), conversation.session_id.clone())
                {
                    return Err(GraphInputError(format!(
                        "DAG child {:?} has multiple fork parents {:?} and {:?}",
                        fork.child, previous, conversation.session_id
                    )));
                }
                children.push(fork.child.clone());
            }
            children.extend(
                turn.spawns
                    .iter()
                    .flat_map(|spawn| spawn.children.iter().cloned()),
            );
        }
        for child in &children {
            if !ids.contains(child.as_str()) {
                return Err(GraphInputError(format!(
                    "DAG session {:?} references unknown child {:?}",
                    conversation.session_id, child
                )));
            }
        }
        edges.extend(
            children
                .into_iter()
                .map(|child| (conversation.session_id.clone(), child)),
        );
    }
    if let Some(child) = pre_spawns
        .iter()
        .find(|child| fork_parent.contains_key(*child))
    {
        return Err(GraphInputError(format!(
            "DAG child {child:?} is both a pre-session spawn and a fork target"
        )));
    }
    let cycle_nodes = program
        .conversations
        .iter()
        .map(|conversation| conversation.session_id.as_str())
        .collect();
    if let Some(cycle) = find_graph_cycle(
        &cycle_nodes,
        edges
            .iter()
            .map(|(source, target)| (source.as_str(), target.as_str())),
    ) {
        return Err(GraphInputError(graph_cycle_message(&cycle)));
    }
    for conversation in &program.conversations {
        // A `message_array_with_responses` turn is sent as its own complete
        // array, so a system prompt may lead every turn but no later position
        // (oracle `_validate_isolated_system_placement`). A
        // `message_array_without_responses` snapshot repeats its leading system
        // message as part of the required prefix extension; only a system in a
        // later position is invalid. Both modes reject FORK targets because
        // their self-authored arrays cannot inherit the parent's context.
        if matches!(
            conversation.context_mode,
            Some(
                ConversationContextMode::MessageArrayWithResponses
                    | ConversationContextMode::MessageArrayWithoutResponses
            )
        ) {
            let is_snapshot = conversation.context_mode
                == Some(ConversationContextMode::MessageArrayWithoutResponses);
            let mode = if is_snapshot {
                "message_array_without_responses"
            } else {
                "message_array_with_responses"
            };
            if fork_parent.contains_key(&conversation.session_id) {
                return Err(GraphInputError(format!(
                    "dag_jsonl session {:?} is a FORK target with context_mode {mode}; \
                     payload isolation drops the inherited parent context and is only valid \
                     on fresh-context SPAWN branches",
                    conversation.session_id
                )));
            }
            if let Some(turn_index) = conversation
                .turns
                .iter()
                .position(|turn| turn.has_non_leading_system)
            {
                let array_kind = if is_snapshot {
                    "a snapshot turn's array"
                } else {
                    "an isolated turn's array"
                };
                return Err(GraphInputError(format!(
                    "DAG session {:?} turn {turn_index}: a system message must be the first \
                     message of {array_kind}",
                    conversation.session_id
                )));
            }
            continue;
        }
        for (turn_index, turn) in conversation.turns.iter().enumerate() {
            if (turn_index > 0 || fork_parent.contains_key(&conversation.session_id))
                && turn.has_system
            {
                return Err(GraphInputError(format!(
                    "DAG session {:?} turn {turn_index} contains a non-root system message",
                    conversation.session_id
                )));
            }
        }
    }
    Ok(())
}

/// The oracle's branch identifier for a branch declared on `session` turn
/// `turn`: `"{session}:{turn}"`, suffixed when several branches share a turn.
pub fn dag_jsonl_branch_id(session: &str, turn: usize, suffix: Option<&str>) -> String {
    suffix.map_or_else(
        || format!("{session}:{turn}"),
        |suffix| format!("{session}:{turn}:{suffix}"),
    )
}

/// Direct graph-input construction failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphInputError(pub String);

/// Render an error together with its `source()` chain as one message.
///
/// [`GraphInputError`] carries a plain string, so a cause has to be folded
/// into that string here or it is lost: the CLI's console reader walks
/// `Error::source()` and would otherwise stop at a class label such as
/// `dataset I/O error` and never print the reason (`Is a directory
/// (os error 21)`).
///
/// A cause whose `Display` already appears in the rendered text is skipped.
/// Several `DatasetError` variants embed their source's text in their own
/// `Display`, and a `#[error(transparent)]` variant repeats it verbatim, so
/// appending unconditionally would print one failure twice.
fn rendered_error_chain(error: &dyn Error) -> String {
    let mut rendered = error.to_string();
    let mut cause = error.source();
    while let Some(current) = cause {
        let text = current.to_string();
        if !text.is_empty() && !rendered.contains(&text) {
            rendered.push_str(": ");
            rendered.push_str(&text);
        }
        cause = current.source();
    }
    rendered
}

impl Display for GraphInputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for GraphInputError {}

#[cfg(test)]
mod tests {
    use crate::dataset::{DatasetSource, LoadConfig};
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use serde_json::json;

    use super::*;

    async fn load(value: serde_json::Value) -> Result<GraphInputBundle, GraphInputError> {
        compile_dag_jsonl_input(
            GraphInputConfig {
                load: LoadConfig::new(DatasetSource::Inline(value)),
                root_limit: None,
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
    }

    async fn load_with_options(
        value: serde_json::Value,
        options: serde_json::Value,
    ) -> Result<GraphInputBundle, GraphInputError> {
        let mut load = LoadConfig::new(DatasetSource::Inline(value));
        load.options = options.as_object().expect("options object").clone();
        compile_dag_jsonl_input(
            GraphInputConfig {
                load,
                root_limit: None,
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
    }

    /// Captures WARN events' `message` fields for the load-time warning
    /// assertions (the subscriber shape mirrors `aiperf_core::config::validate`'s
    /// `WarningMessages` test helper).
    struct WarningMessages(Arc<std::sync::Mutex<Vec<String>>>);

    impl tracing::Subscriber for WarningMessages {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.level() == &tracing::Level::WARN
        }

        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            struct Message(Option<String>);

            impl tracing::field::Visit for Message {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    if field.name() == "message" {
                        self.0 = Some(format!("{value:?}"));
                    }
                }
            }

            let mut message = Message(None);
            event.record(&mut message);
            if let Some(message) = message.0 {
                self.0.lock().unwrap().push(message);
            }
        }

        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    /// Run `future` under a WARN-level capture and return every warning
    /// message joined by newlines. `tokio::test` is a current-thread runtime,
    /// so the thread-local default subscriber sees the load.
    async fn capture_warnings<F>(future: F) -> String
    where
        F: std::future::Future<Output = Result<GraphInputBundle, GraphInputError>>,
    {
        let messages = Arc::new(std::sync::Mutex::new(Vec::new()));
        let subscriber = tracing::subscriber::set_default(WarningMessages(Arc::clone(&messages)));
        let result = future.await;
        drop(subscriber);
        result.expect("fixture load");
        messages.lock().unwrap().join("\n")
    }

    /// Oracle `_delay_cap.DelayCapTracker.log_summary` uncapped branch: one
    /// load-time warning when an authored delay exceeds 60 s with no cap set,
    /// so a typo cannot silently hang the benchmark.
    #[tokio::test]
    async fn huge_uncapped_delay_warns_once_with_the_oracle_text() {
        let output = capture_warnings(load(json!([{
            "session_id":"a",
            "turns":[
                {"messages":[{"role":"user","content":"x"}]},
                {"messages":[{"role":"user","content":"x"}],"delay":99_999_999.0}
            ]
        }])))
        .await;
        assert!(
            output.contains(
                "Authored inter-turn delay exceeds 60s on 1 turn(s) (max observed: 99,999,999.0 ms). \
                 The benchmark will sleep for that long before dispatching. \
                 Pass --inter-turn-delay-cap-seconds to clamp, or fix the authored delay."
            ),
            "uncapped-huge warning: {output}"
        );
    }

    /// The warning is per load, not per turn: several over-threshold delays
    /// across conversations collapse into one line carrying the count and the
    /// largest observed delay.
    #[tokio::test]
    async fn uncapped_warning_counts_every_turn_across_conversations() {
        let output = capture_warnings(load(json!([
            {"session_id":"a","turns":[
                {"messages":[{"role":"user","content":"x"}],"delay":70_000.0},
                {"messages":[{"role":"user","content":"x"}],"delay":120_000.0}
            ]},
            {"session_id":"b","turns":[
                {"messages":[{"role":"user","content":"x"}]},
                {"messages":[{"role":"user","content":"x"}],"delay":90_000.0}
            ]}
        ])))
        .await;
        assert_eq!(
            output
                .matches("Authored inter-turn delay exceeds 60s")
                .count(),
            1,
            "one line per load: {output}"
        );
        assert!(
            output.contains("on 3 turn(s) (max observed: 120,000.0 ms)"),
            "count and max across conversations: {output}"
        );
    }

    /// A configured cap clamps instead of warning, and a below-threshold
    /// delay never warns at all.
    #[tokio::test]
    async fn capped_and_sub_threshold_delays_do_not_warn() {
        let capped = capture_warnings(load_with_options(
            json!([{
                "session_id":"a",
                "turns":[
                    {"messages":[{"role":"user","content":"x"}]},
                    {"messages":[{"role":"user","content":"x"}],"delay":99_999_999.0}
                ]
            }]),
            json!({"inter_turn_delay_cap_seconds": 1.0}),
        ))
        .await;
        assert!(
            !capped.contains("Authored inter-turn delay exceeds"),
            "a configured cap suppresses the uncapped warning: {capped}"
        );

        let sub_threshold = capture_warnings(load(json!([{
            "session_id":"a",
            "turns":[
                {"messages":[{"role":"user","content":"x"}]},
                {"messages":[{"role":"user","content":"x"}],"delay":59_999.0}
            ]
        }])))
        .await;
        assert!(
            !sub_threshold.contains("Authored inter-turn delay exceeds"),
            "below 60 s nothing warns: {sub_threshold}"
        );
    }

    /// The configured delay cap bounds a sampled think-time draw even when the
    /// orchestrator authors no upper clamp: the oracle defaults the sampled
    /// maximum to the cap, so a lognormal draw can never exceed it.
    #[tokio::test]
    async fn delay_cap_bounds_sampled_think_time_without_an_authored_max() {
        let bundle = load_with_options(
            json!([
                {
                    "session_id":"root","orchestrator":true,"rounds":1,
                    "spawns":["child"],"think_time_ms":5000.0,
                    "think_time_sigma":0.5,"think_time_min_ms":100.0
                },
                {
                    "session_id":"child",
                    "turns":[{"messages":[{"role":"user","content":"c"}]}]
                }
            ]),
            json!({"inter_turn_delay_cap_seconds": 1.0}),
        )
        .await
        .expect("capped orchestrator loads");
        let gate = bundle.programs[0]
            .profiling
            .graph
            .nodes
            .values()
            .find_map(|node| match node {
                aiperf_core::model::graph::model::ExecutableGraphNode::NoRequest(gate) => {
                    Some(gate)
                }
                _ => None,
            })
            .expect("the entry gate lowers");
        let spec = gate
            .control
            .think_time
            .expect("the entry gate carries think time");
        assert_eq!(spec.median_ms, 1000.0, "the stamped median is clamped");
        assert_eq!(spec.min_ms, Some(100.0));
        assert_eq!(
            spec.max_ms,
            Some(1000.0),
            "the cap becomes the sampled upper bound when no maximum is authored"
        );
    }

    #[test]
    fn uncapped_summary_renders_like_cpython() {
        let mut summary = UncappedDelaySummary::default();
        assert_eq!(summary.warning(), None);
        summary.observe(1_500.0);
        assert_eq!(summary.warning(), None, "sub-threshold never warns");
        summary.observe(60_000.0);
        assert_eq!(
            summary.warning(),
            None,
            "the threshold is strictly exceeded"
        );
        summary.observe(1_234_567.0);
        assert_eq!(
            summary.warning().as_deref(),
            Some(
                "Authored inter-turn delay exceeds 60s on 1 turn(s) (max observed: 1,234,567.0 ms). \
                 The benchmark will sleep for that long before dispatching. \
                 Pass --inter-turn-delay-cap-seconds to clamp, or fix the authored delay."
            )
        );
        assert_eq!(comma_grouped_f1(0.0), "0.0");
        assert_eq!(comma_grouped_f1(2_000.0), "2,000.0");
    }

    #[tokio::test]
    async fn graph_route_lowers_every_context_mode() {
        for mode in [
            "deltas_without_responses",
            "deltas_with_responses",
            "message_array_with_responses",
            "message_array_without_responses",
        ] {
            let lowered = load(json!([{
                "session_id":"root",
                "turns":[{"messages":[{"role":"user","content":"q"}]}],
                "context_mode":mode
            }]))
            .await;
            assert!(lowered.is_ok(), "{mode}: {:?}", lowered.err());
        }
    }

    /// A payload-isolated FORK target is refused at load with the oracle's
    /// wording on the graph route too, ahead of the graph context-mode policy.
    #[tokio::test]
    async fn graph_route_refuses_a_payload_isolated_fork_target() {
        let Err(GraphInputError(message)) = load(json!([
            {"session_id":"root","turns":[
                {"messages":[{"role":"user","content":"q"}],"forks":["child"]}
            ]},
            {"session_id":"child","context_mode":"message_array_with_responses",
             "turns":[{"messages":[{"role":"user","content":"c"}]}]}
        ]))
        .await
        else {
            panic!("a payload-isolated FORK target must not lower");
        };
        assert_eq!(
            message,
            "dag_jsonl session \"child\" is a FORK target with context_mode \
             message_array_with_responses; payload isolation drops the inherited parent \
             context and is only valid on fresh-context SPAWN branches"
        );
    }

    /// Snapshot arrays repeat their leading system message in every valid
    /// prefix extension. A later system remains invalid, and the message-array
    /// FORK refusal applies even when the target has no system message.
    #[tokio::test]
    async fn snapshot_system_placement_allows_leading_but_rejects_nonleading_and_fork() {
        let system = || json!({"role":"system","content":"sys"});
        let user = |text: &str| json!({"role":"user","content":text});
        let bundle = load(json!([{
            "session_id":"root",
            "context_mode":"message_array_without_responses",
            "turns":[
                {"messages":[system(),user("q0")]},
                {"messages":[system(),user("q0"),user("q1")]}
            ]
        }]))
        .await
        .expect("a leading system is part of every valid snapshot prefix");
        assert_eq!(bundle.metadata.node_count, 2);

        let Err(GraphInputError(nonleading)) = load(json!([{
            "session_id":"root",
            "context_mode":"message_array_without_responses",
            "turns":[
                {"messages":[system(),user("q0")]},
                {"messages":[system(),user("q0"),user("q1"),system()]}
            ]
        }]))
        .await
        else {
            panic!("a system after the first snapshot message must be rejected");
        };
        assert!(nonleading.contains("turn 1"), "{nonleading}");
        assert!(
            nonleading.contains("first message of a snapshot turn's array"),
            "{nonleading}"
        );

        let Err(GraphInputError(fork)) = load(json!([
            {"session_id":"root","turns":[
                {"messages":[user("q")],"forks":["child"]}
            ]},
            {"session_id":"child","context_mode":"message_array_without_responses",
             "turns":[{"messages":[user("c")]}]}
        ]))
        .await
        else {
            panic!("a snapshot FORK target must not lower");
        };
        assert_eq!(
            fork,
            "dag_jsonl session \"child\" is a FORK target with context_mode \
             message_array_without_responses; payload isolation drops the inherited parent \
             context and is only valid on fresh-context SPAWN branches"
        );
    }

    #[tokio::test]
    async fn direct_compiler_builds_fork_spawn_and_join_without_dataset_composition() {
        let bundle = load(json!([
            {"session_id":"root","turns":[
                {"messages":[{"role":"user","content":"root"}],
                 "forks":[{"child":"fork","background":true}],
                 "spawns":[{"children":["spawn"],"join_at":1}]},
                {"messages":[{"role":"user","content":"joined"}]}
            ]},
            {"session_id":"fork","turns":[{"messages":[{"role":"user","content":"fork"}]}]},
            {"session_id":"spawn","turns":[{"messages":[{"role":"user","content":"spawn"}]}]}
        ]))
        .await
        .unwrap();
        assert_eq!(bundle.metadata.root_count, 1);
        assert_eq!(bundle.metadata.node_count, 4);
        let graph = &bundle.programs[0].profiling.graph;
        let root0 = graph
            .nodes
            .values()
            .find(|node| {
                node.metadata().and_then(|metadata| {
                    metadata
                        .get("conversation_id")
                        .and_then(serde_json::Value::as_str)
                }) == Some("root")
                    && node.metadata().and_then(|metadata| {
                        metadata
                            .get("turn_index")
                            .and_then(serde_json::Value::as_u64)
                    }) == Some(0)
            })
            .and_then(aiperf_core::model::graph::model::ExecutableGraphNode::as_llm)
            .unwrap();
        let fork = graph
            .nodes
            .values()
            .find(|node| {
                node.metadata().and_then(|metadata| {
                    metadata
                        .get("conversation_id")
                        .and_then(serde_json::Value::as_str)
                }) == Some("fork")
            })
            .and_then(aiperf_core::model::graph::model::ExecutableGraphNode::as_llm)
            .unwrap();
        let spawn = graph
            .nodes
            .values()
            .find(|node| {
                node.metadata().and_then(|metadata| {
                    metadata
                        .get("conversation_id")
                        .and_then(serde_json::Value::as_str)
                }) == Some("spawn")
            })
            .and_then(aiperf_core::model::graph::model::ExecutableGraphNode::as_llm)
            .unwrap();
        let joined = graph
            .nodes
            .values()
            .find(|node| {
                node.metadata().and_then(|metadata| {
                    metadata
                        .get("conversation_id")
                        .and_then(serde_json::Value::as_str)
                }) == Some("root")
                    && node.metadata().and_then(|metadata| {
                        metadata
                            .get("turn_index")
                            .and_then(serde_json::Value::as_u64)
                    }) == Some(1)
            })
            .and_then(aiperf_core::model::graph::model::ExecutableGraphNode::as_llm)
            .unwrap();
        assert!(
            fork.splice_channels(graph)
                .unwrap()
                .any(|channel| channel == root0.output)
        );
        assert_eq!(spawn.splice_channels(graph).unwrap().count(), 0);
        assert_eq!(joined.inputs[0].channel, spawn.output);
    }

    /// The parser records whether each turn carries a `system` role message,
    /// and the topology pass reads that flag instead of re-parsing the wire:
    /// turn 0 of a root conversation may carry one, every later turn and every
    /// fork child's turn 0 may not.
    #[tokio::test]
    async fn non_root_system_message_is_rejected_from_the_parsed_turn_flag() {
        assert!(
            load(json!([{
                "session_id":"root",
                "turns":[{"messages":[
                    {"role":"system","content":"sys"},
                    {"role":"user","content":"q"}
                ]}]
            }]))
            .await
            .is_ok(),
            "a root's first turn may carry a system message"
        );
        let Err(error) = load(json!([{
            "session_id":"root",
            "turns":[
                {"messages":[{"role":"user","content":"q"}]},
                {"messages":[{"role":"system","content":"sys"}]}
            ]
        }]))
        .await
        else {
            panic!("a later turn must not carry a system message");
        };
        assert!(
            error.0.contains("non-root system message"),
            "later turn: {error}"
        );
        let Err(error) = load(json!([
            {"session_id":"root","turns":[
                {"messages":[{"role":"user","content":"q"}],
                 "forks":[{"child":"fork","background":true}]}
            ]},
            {"session_id":"fork","turns":[
                {"messages":[{"role":"system","content":"sys"}]}
            ]}
        ]))
        .await
        else {
            panic!("a fork child's turn 0 must not carry a system message");
        };
        assert!(
            error.0.contains("non-root system message"),
            "fork child turn 0: {error}"
        );
    }

    #[tokio::test]
    async fn topology_errors_fail_inside_the_direct_compiler() {
        assert!(
            load(json!([{
                "session_id":"root",
                "turns":[{"messages":[{"role":"user"}],"spawns":["missing"]}]
            }]))
            .await
            .is_err()
        );
        assert!(
            load(json!([
                {"session_id":"a","turns":[{"messages":[{"role":"user"}],"spawns":["b"]}]},
                {"session_id":"b","turns":[{"messages":[{"role":"user"}],"spawns":["a"]}]}
            ]))
            .await
            .is_err()
        );
    }

    /// A remote source whose load fails must not carry its credentials into
    /// the diagnostic. The loader-error prefix is the source label, and
    /// `DatasetSource::label` returns a URL verbatim, so an unredacted prefix
    /// would print the userinfo and any credential query parameter.
    #[tokio::test]
    async fn url_source_load_error_redacts_credentials() {
        struct FailingFetcher;

        #[async_trait::async_trait]
        impl crate::dataset::DatasetFetcher for FailingFetcher {
            async fn fetch(
                &self,
                _url: &str,
                _cache_key: &str,
                _bearer_token: Option<&str>,
            ) -> crate::dataset::Result<Bytes> {
                Err(crate::dataset::DatasetError::Validation(
                    "connection refused".into(),
                ))
            }

            async fn fetch_uncached(
                &self,
                _url: &str,
                _bearer_token: Option<&str>,
                _max_response_body_bytes: Option<u64>,
            ) -> crate::dataset::Result<Bytes> {
                Err(crate::dataset::DatasetError::Validation(
                    "connection refused".into(),
                ))
            }
        }

        let mut load = LoadConfig::new(DatasetSource::Url(
            "https://user:password@example.invalid/data?token=secret".into(),
        ));
        load.fetcher = Arc::new(FailingFetcher);
        let error = compile_dag_jsonl_input(
            GraphInputConfig {
                load,
                root_limit: None,
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        .err()
        .expect("the injected fetch fails");
        let rendered = error.to_string();
        assert!(
            rendered.contains("example.invalid"),
            "the host stays visible: {rendered}"
        );
        for secret in ["user", "password", "secret"] {
            assert!(
                !rendered.contains(secret),
                "credential {secret:?} leaked into {rendered}"
            );
        }
    }

    /// The redacted loader-error prefix is not the only rendering of the
    /// source: the row origin a loader embeds in its own message repeats it.
    /// A body that parses as JSON but is not a DAG conversation fails after
    /// acquisition, and that inner JSON-origin pointer must be redacted too —
    /// otherwise the credentials the outer prefix hides reappear inside it.
    #[tokio::test]
    async fn url_source_row_origin_redacts_credentials() {
        struct BodyFetcher;

        #[async_trait::async_trait]
        impl crate::dataset::DatasetFetcher for BodyFetcher {
            async fn fetch(
                &self,
                _url: &str,
                _cache_key: &str,
                _bearer_token: Option<&str>,
            ) -> crate::dataset::Result<Bytes> {
                Ok(Bytes::from_static(b"{}"))
            }

            async fn fetch_uncached(
                &self,
                _url: &str,
                _bearer_token: Option<&str>,
                _max_response_body_bytes: Option<u64>,
            ) -> crate::dataset::Result<Bytes> {
                Ok(Bytes::from_static(b"{}"))
            }
        }

        let mut load = LoadConfig::new(DatasetSource::Url(
            "https://user:password@example.invalid/data?token=secret&api_key=secret".into(),
        ));
        load.fetcher = Arc::new(BodyFetcher);
        let error = compile_dag_jsonl_input(
            GraphInputConfig {
                load,
                root_limit: None,
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        .err()
        .expect("`{}` is not a DAG conversation");
        let rendered = error.to_string();
        assert!(
            rendered.contains("example.invalid"),
            "the host stays visible: {rendered}"
        );
        assert!(
            rendered.contains("#/0"),
            "the inner row origin stays useful: {rendered}"
        );
        for secret in ["user", "password", "secret"] {
            assert!(
                !rendered.contains(secret),
                "credential {secret:?} leaked into the row origin: {rendered}"
            );
        }
    }

    #[tokio::test]
    async fn root_limit_is_applied_only_after_complete_program_validation() {
        let bundle = compile_dag_jsonl_input(
            GraphInputConfig {
                load: LoadConfig::new(DatasetSource::Inline(json!([
                    {"session_id":"root","turns":[
                        {"messages":[{"role":"user","content":"root"}],"spawns":["child"]}
                    ]},
                    {"session_id":"child","turns":[
                        {"messages":[{"role":"user","content":"child"}]}
                    ]},
                    {"session_id":"other","turns":[
                        {"messages":[{"role":"user","content":"other"}]}
                    ]}
                ]))),
                root_limit: Some(1),
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
        assert_eq!(bundle.metadata.root_count, 1);
        assert_eq!(bundle.metadata.node_count, 2);
    }

    /// The parallel token-count pass must attach each turn's own count to that
    /// turn's node, in authored order. A node stamps its whole static prompt,
    /// so turn `k` carries the sum of turns `0..=k`.
    ///
    /// Every conversation carries turns of different lengths, so a pass that
    /// mis-associates or reorders counts (for example by collecting out of
    /// order) lands a neighbouring turn's count on the node and fails here.
    #[tokio::test]
    async fn parallel_token_counts_match_the_sequential_reference_per_turn() {
        let tokenizer = TiktokenTokenizer::builtin();
        let conversations = [
            (
                "alpha",
                [
                    "a",
                    "a longer second turn",
                    "a much longer third turn with several words in it",
                ],
            ),
            (
                "beta",
                [
                    "short",
                    "medium length text",
                    "the longest text of all the conversations in this corpus",
                ],
            ),
            ("gamma", ["x", "yy", "zzz"]),
        ];
        let corpus = serde_json::Value::Array(
            conversations
                .iter()
                .map(|(id, turns)| {
                    json!({
                        "session_id": id,
                        "turns": turns
                            .iter()
                            .map(|text| json!({"messages": [{"role": "user", "content": text}]}))
                            .collect::<Vec<_>>(),
                    })
                })
                .collect(),
        );
        let bundle = load(corpus).await.unwrap();
        // Each unreferenced conversation is its own root trace, so the nodes
        // are spread across programs; search them all.
        let nodes = bundle
            .programs
            .iter()
            .flat_map(|program| program.profiling.graph.nodes.values())
            .filter_map(aiperf_core::model::graph::model::ExecutableGraphNode::as_llm)
            .collect::<Vec<_>>();

        for (id, turns) in conversations {
            let mut expected = 0;
            for (turn_index, text) in turns.iter().enumerate() {
                let messages =
                    serde_json::to_vec(&json!([{"role": "user", "content": text}])).unwrap();
                let (own, _) = dag_jsonl_turn_token_counts(&messages, None, &tokenizer).unwrap();
                expected += own.expect("text turns are counted");
                let node = nodes
                    .iter()
                    .find(|node| {
                        node.metadata
                            .get("conversation_id")
                            .and_then(serde_json::Value::as_str)
                            == Some(id)
                            && node
                                .metadata
                                .get("turn_index")
                                .and_then(serde_json::Value::as_u64)
                                == Some(turn_index as u64)
                    })
                    .unwrap_or_else(|| panic!("{id} turn {turn_index} must lower to a node"));
                assert_eq!(
                    node.metadata["input_tokens"],
                    json!(expected),
                    "{id} turn {turn_index} carried the wrong token count"
                );
            }
        }
    }

    /// One conversation whose single turn carries the given fork children.
    fn conversation(
        id: &str,
        pre_session_spawns: &[&str],
        forks: &[&str],
    ) -> crate::graph::dag_source::DagJsonlConversation {
        crate::graph::dag_source::DagJsonlConversation {
            origin: crate::dataset::RowOrigin::Inline { index: 0 },
            session_id: id.to_owned(),
            turns: vec![crate::graph::dag_source::DagJsonlTurn {
                messages: Bytes::from_static(br#"[{"role":"user","content":"hi"}]"#),
                model: None,
                endpoint: None,
                streaming: None,
                max_tokens: None,
                tools: None,
                raw_system: None,
                extra: None,
                extra_headers: None,
                request_parameters: None,
                no_request: None,
                forks: forks
                    .iter()
                    .map(|child| crate::graph::dag_source::DagJsonlFork {
                        child: (*child).to_owned(),
                        background: false,
                    })
                    .collect(),
                spawns: Vec::new(),
                delay_ms: 0.0,
                timestamp_ms: None,
                has_system: false,
                has_non_leading_system: false,
            }],
            pre_session_spawns: pre_session_spawns
                .iter()
                .map(|id| (*id).to_owned())
                .collect(),
            context_mode: None,
        }
    }

    /// The pre-session-spawn-versus-fork refusal must name the same child on
    /// every run.
    ///
    /// When two children are both pre-session spawns and fork targets the
    /// refusal has a choice of which one to name. `pre_spawns` is a `BTreeSet`
    /// so the refusal names the same child on every run; a randomized-order
    /// `HashSet` would print `"c1"` on some runs and `"c2"` on others, a
    /// diagnostic a user cannot reproduce or diff. The loop repeats enough
    /// times that accidental agreement is extremely unlikely, so a `HashSet`
    /// implementation would fail instead of passing on a coin flip.
    #[test]
    fn pre_session_spawn_and_fork_refusal_is_reproducible() {
        let program = DagJsonlProgram {
            conversations: vec![
                conversation("root", &["c1", "c2"], &["c1", "c2"]),
                conversation("c1", &[], &[]),
                conversation("c2", &[], &[]),
            ],
        };

        let mut messages = BTreeSet::new();
        for _ in 0..256 {
            let error = validate_dag_jsonl_topology(&program)
                .expect_err("a child cannot be both a pre-session spawn and a fork target");
            messages.insert(error.0);
        }

        assert_eq!(
            messages.len(),
            1,
            "the refusal must be identical on every run, saw: {messages:?}"
        );
        let message = messages.into_iter().next().expect("one refusal message");
        assert!(
            message.contains("\"c1\""),
            "sorted iteration names the first child: {message}"
        );
    }
}
