// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compose native agentic dataset rows into the existing static graph executor.

use super::*;
use crate::dataset::loaders::agentic::{
    AgenticRequest, DEFAULT_MAX_EXPANDED_TOKENS, load_agentic_mooncake,
    load_applied_compute_agentic,
};
use crate::graph::recorded_trace::content::{CorpusShared, RecordedContentSynthesizer};
use aiperf_core::model::graph::model::{
    ChannelRequirement, ChannelSpec, Count, ExecutableGraphNode, GraphRecord, GraphTracePlan,
    GraphTraceProgram, LlmNode, START_NODE_ID, StaticEdge, TOKEN_IDS_HANDLE_METADATA_KEY,
    TOKEN_IDS_PROVENANCE_METADATA_KEY, TraceRecord,
};

/// A source control that cannot be replayed without changing its meaning.
#[derive(Debug)]
pub enum AgenticAdmissionError {
    /// The graph concurrency scheduler cannot preserve this virtual arrival.
    RootArrival {
        /// Milliseconds after the format's virtual run origin, zero.
        offset_ms: f64,
    },
    /// A text prefix would change the complete recorded token geometry.
    SystemPrompt,
}
impl fmt::Display for AgenticAdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RootArrival { offset_ms } => write!(
                f,
                "agentic root arrival offset {offset_ms} ms from virtual run origin 0 is unsupported: graph scheduling cannot honour nonzero run-origin arrivals"
            ),
            Self::SystemPrompt => f.write_str(
                "agentic system_prompt is unsupported: token IDs specify the complete prompt",
            ),
        }
    }
}
impl std::error::Error for AgenticAdmissionError {}

#[derive(Debug)]
pub(super) struct AgenticRunnerGraphInputAdapter(pub &'static str);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    #[serde(rename = "type")]
    kind: String,
    format: String,
    #[serde(default)]
    path: Option<PathBuf>,
    #[serde(default)]
    records: Option<Box<RawValue>>,
    #[serde(default = "default_sequential")]
    sampling: String,
    #[serde(default)]
    random_seed: Option<u64>,
    #[serde(default)]
    entries: Option<usize>,
    #[serde(default)]
    options: Map<String, Value>,
    #[serde(default)]
    system_prompt: Option<String>,
}

#[async_trait(?Send)]
impl GraphInputAdapter for AgenticRunnerGraphInputAdapter {
    fn format(&self) -> &'static str {
        self.0
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        let input: Input = decode_graph_input(raw).context("decoding agentic graph input")?;
        if input.system_prompt.is_some() {
            return Err(AgenticAdmissionError::SystemPrompt.into());
        }
        ensure!(
            input.kind == "file" && input.format == self.0,
            "agentic graph adapter requires its matching file format"
        );
        ensure!(
            input.sampling == "sequential",
            "agentic graph input requires sequential sampling"
        );
        ensure!(
            input.path.is_some() ^ input.records.is_some(),
            "agentic input requires exactly one of path or records"
        );
        ensure!(input.entries != Some(0), "agentic entries must be positive");
        ensure!(
            input
                .options
                .keys()
                .all(|key| matches!(key.as_str(), "block_size" | "max_expanded_tokens")),
            "agentic input supports only options.block_size and options.max_expanded_tokens"
        );
        let block_size = input
            .options
            .get("block_size")
            .map(|value| {
                value
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|n| *n > 0 && *n <= u32::MAX as usize)
                    .ok_or_else(|| {
                        anyhow!("agentic options.block_size must be a positive 32-bit integer")
                    })
            })
            .transpose()?
            .unwrap_or(512);
        let max_expanded_tokens = input.options.get("max_expanded_tokens").map(|value| {
            value.as_u64().and_then(|n| usize::try_from(n).ok()).filter(|n| *n > 0)
                .ok_or_else(|| anyhow!("agentic options.max_expanded_tokens must be a positive platform-sized integer"))
        }).transpose()?.unwrap_or(DEFAULT_MAX_EXPANDED_TOKENS);
        let seed = input.random_seed.or(context.run_random_seed).unwrap_or(0);
        note_authored_source(
            context,
            input.path.as_deref(),
            input.records.as_deref(),
            Some(seed),
        );
        let source = match (input.path, input.records) {
            (Some(path), None) => DatasetSource::Path(path),
            (None, Some(records)) => recorded_inline_source(&records),
            _ => anyhow::bail!("an agentic graph input requires exactly one of path or records"),
        };
        let requests = match self.0 {
            "agentic_mooncake" => load_agentic_mooncake(&source, block_size, max_expanded_tokens)?,
            "applied_compute_agentic" => {
                load_applied_compute_agentic(&source, block_size, max_expanded_tokens)?
            }
            _ => bail!("unknown native agentic format"),
        };
        let components = components(&requests)?;
        if let Some(root) = requests
            .iter()
            .find(|r| r.wait_for.is_empty() && r.not_before_ms != 0.0)
        {
            return Err(AgenticAdmissionError::RootArrival {
                offset_ms: root.not_before_ms,
            }
            .into());
        }
        let shared = CorpusShared::new(context.tokenizer, PromptCorpus::Random, seed)?;
        let mut content = shared.synthesizer();
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = Vec::new();
        for (ordinal, members) in components.into_iter().enumerate() {
            if input.entries.is_some_and(|limit| ordinal >= limit) {
                break;
            }
            let mut graph = GraphRecord::default();
            for index in &members {
                let request = &requests[*index];
                let hashes = request
                    .hashes
                    .iter()
                    .map(|id| i128::from(*id))
                    .collect::<Vec<_>>();
                let mut ids = content.block_tokens(&hashes, block_size, None)?;
                ids.truncate(request.input_tokens);
                ensure!(
                    ids.len() == request.input_tokens,
                    "agentic input length disagrees with block expansion"
                );
                let handle = store.intern_token_ids(&ids)?;
                let output = format!("{}:output", request.id);
                Arc::make_mut(&mut graph.state).insert(
                    output.clone(),
                    ChannelSpec {
                        unused_output: true,
                        ..Default::default()
                    },
                );
                let node = LlmNode {
                    output,
                    streaming: true,
                    // Static edges wake a target; input counts establish the
                    // AND barrier before its per-edge completion deadlines are
                    // evaluated. Edges alone do not implement wait_for fan-in.
                    inputs: request
                        .wait_for
                        .iter()
                        .map(|id| ChannelRequirement {
                            channel: format!("{id}:output"),
                            count: Count::N(1),
                        })
                        .collect(),
                    min_start_delay_us: None,
                    max_tokens: Some(request.output_tokens),
                    program: Default::default(),
                    current_turn_messages: None,
                    request: None,
                    recorded_assistant_response: None,
                    metadata: BTreeMap::from([
                        (
                            TOKEN_IDS_HANDLE_METADATA_KEY.into(),
                            Value::from(handle.raw()),
                        ),
                        (
                            TOKEN_IDS_PROVENANCE_METADATA_KEY.into(),
                            Value::from("length_only"),
                        ),
                        ("session_id".into(), Value::from(request.session.clone())),
                        ("input_tokens".into(), Value::from(request.input_tokens)),
                    ]),
                };
                Arc::make_mut(&mut graph.nodes)
                    .insert(request.id.clone(), ExecutableGraphNode::Llm(node));
                if request.wait_for.is_empty() {
                    graph.edges.push(edge(
                        START_NODE_ID,
                        &request.id,
                        None,
                        Some(request.not_before_ms * 1000.0),
                    ));
                } else {
                    for predecessor in &request.wait_for {
                        graph.edges.push(edge(
                            predecessor,
                            &request.id,
                            Some(request.delay_ms * 1000.0),
                            None,
                        ));
                    }
                }
            }
            let issues = aiperf_core::model::graph::validate::validate(&graph);
            ensure!(
                issues.is_empty(),
                "invalid agentic dependency graph: {}",
                issues
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("; ")
            );
            let root = members
                .iter()
                .map(|index| &requests[*index])
                .filter(|request| request.wait_for.is_empty())
                .min_by(|a, b| {
                    a.not_before_ms
                        .total_cmp(&b.not_before_ms)
                        .then(a.id.cmp(&b.id))
                })
                .context("agentic dependency component has no root")?;
            programs.push(GraphTraceProgram::static_graph(GraphTracePlan {
                graph,
                trace: TraceRecord {
                    id: root.id.clone(),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                },
                arrival_offset_ns: None,
            }));
        }
        let metadata = GraphInputMetadata {
            format: self.0.into(),
            root_count: programs.len(),
            node_count: programs
                .iter()
                .map(|p| p.profiling.graph.llm_node_count())
                .sum(),
            warning_facts: Vec::new(),
        };
        let bundle = GraphInputBundle {
            programs,
            segments: Arc::new(store.freeze()?),
            metadata,
            concurrent_windows: None,
        };
        Ok(PreparedRunnerGraphInput {
            bundle,
            remote_provenance: None,
            random_seed: Some(seed),
            default_output_tokens: 1,
            allow_dataset_wrap: false,
            t_star_window: TStarWindow::default(),
            cache_bust_target: CacheBustTarget::None,
            cache_bust_media_uuids: false,
            recorded_agent_manifest_digest: None,
            catalog: None,
            lazy_recipe: None,
            refusal_set: GraphRefusalSet::Empty,
        })
    }
}

fn edge(source: &str, target: &str, delay: Option<f64>, floor: Option<f64>) -> StaticEdge {
    StaticEdge {
        source: source.into(),
        target: target.into(),
        delay_after_predecessor_us: delay,
        min_start_delay_us: floor,
        delay_after_predecessor_start_us: None,
        delay_after_predecessor_first_token_us: None,
    }
}

/// Keep a complete weakly connected dependency component in one trace, so its
/// AND-fan-in gates cannot cross independently scheduled trace instances.
fn components(requests: &[AgenticRequest]) -> Result<Vec<Vec<usize>>> {
    let mut index = BTreeMap::new();
    for (ordinal, request) in requests.iter().enumerate() {
        ensure!(
            request.id != START_NODE_ID
                && request.id != aiperf_core::model::graph::model::END_NODE_ID,
            "agentic request {} uses an ID reserved by the graph executor",
            ordinal + 1
        );
        ensure!(
            index.insert(request.id.as_str(), ordinal).is_none(),
            "duplicate agentic request ID at request {}",
            ordinal + 1
        );
    }
    let mut neighbors = vec![Vec::new(); requests.len()];
    for (ordinal, request) in requests.iter().enumerate() {
        let mut seen = BTreeSet::new();
        for predecessor in &request.wait_for {
            let other = *index.get(predecessor.as_str()).with_context(|| {
                format!(
                    "wait_for at request {} names an unknown request",
                    ordinal + 1
                )
            })?;
            ensure!(
                other != ordinal,
                "agentic request {} depends on itself",
                ordinal + 1
            );
            ensure!(
                seen.insert(other),
                "duplicate wait_for dependency at request {}",
                ordinal + 1
            );
            neighbors[ordinal].push(other);
            neighbors[other].push(ordinal);
        }
    }
    let mut visited = vec![false; requests.len()];
    let mut components = Vec::new();
    for start in 0..requests.len() {
        if visited[start] {
            continue;
        }
        let mut members = Vec::new();
        let mut pending = vec![start];
        visited[start] = true;
        while let Some(node) = pending.pop() {
            members.push(node);
            for &other in &neighbors[node] {
                if !visited[other] {
                    visited[other] = true;
                    pending.push(other);
                }
            }
        }
        components.push(members);
    }
    Ok(components)
}
