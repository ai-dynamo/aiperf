// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Executor adapter that projects real run data into the neutral dataset-analysis
//! inputs and writes the `--dry-run` dataset-analysis artifacts.
//!
//! The pure-logic analysis ([`aiperf_core::model::metrics::analysis::analyze`]) and the four
//! sink writers ([`aiperf_results::export::analysis_txt`],
//! [`aiperf_results::export::dataset_analysis`], [`aiperf_results::export::analysis_html`]) are
//! transport-neutral: they consume [`AnalyzedTurn`]/[`AnalyzedRecord`] and know
//! nothing about the engine. This module owns the mapping from captured metric
//! records and the compiled graph input bundle into those neutral inputs, then
//! emits `dataset_analysis.{txt,json,csv,html}` beside the requested base path.
//!
//! On the graph path (recorded `weka_trace`/`dynamo_trace` or authored
//! `dag_jsonl`) the per-request structure is present *statically* in the compiled
//! [`GraphInputBundle`], so a `--dry-run` that dispatches zero records still
//! yields a fully populated dataset characterization: each
//! [`aiperf_core::model::graph::model::LlmNode`] carries its input token count
//! (`metadata["input_tokens"]`), generation cap (`LlmNode::max_tokens`), stable
//! conversation id and turn index, and its ordered static byte views,
//! traversed from the graph-owned
//! [`aiperf_core::segment_store::program::ProgramArena`]. Analysis hashes each exact
//! static message with its preceding prefix, independent of chunk placement.
//! Collision-checked labels represent these identities at message granularity;
//! they are not the source recording's per-block WEKA hash IDs.
//!
//! The scheduled path has no [`GraphInputBundle`]; there turn observations are
//! derived from the retained [`CapturedRecord`] set (block ids absent → the
//! analysis synthesizes identities from length structure).

use std::path::PathBuf;

use anyhow::{Context, Result};

use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::segment_store::program::PromptItem;
use {aiperf_core::model::graph::model::GraphRecord, aiperf_core::model::graph::model::LlmNode};
use {
    aiperf_core::model::metrics::analysis::AnalysisOptions,
    aiperf_core::model::metrics::analysis::AnalyzedRecord,
    aiperf_core::model::metrics::analysis::AnalyzedTurn,
    aiperf_core::model::metrics::analysis::analyze,
};

/// A request to emit the dataset-analysis artifact family.
pub struct DatasetAnalysisRequest {
    /// Base output path; the four artifacts are written beside it using the fixed
    /// `dataset_analysis.*` file names (so `path`'s directory is what matters).
    pub path: PathBuf,
    /// Analysis tuning (block size, explicit LRU capacity point, and the
    /// per-conversation-breakdown toggle honored by
    /// [`aiperf_core::model::metrics::analysis::analyze`]).
    pub options: AnalysisOptions,
}

/// Stable conversation identity for a captured record.
///
/// Prefers the dataset/trace-provided `conversation_id`; falls back to the
/// workload session number so single-turn runs without an explicit conversation
/// id still group into distinct conversations rather than collapsing to one.
fn conversation_key(record: &CapturedRecord) -> String {
    record
        .ingest
        .conversation_id
        .clone()
        .unwrap_or_else(|| format!("session-{}", record.ingest.session_num))
}

/// Map captured metric records into neutral [`AnalyzedRecord`] observations.
///
/// Input-token count is the locally measured ISL; output-token count is the
/// output sequence length (output plus reasoning), preserving absent-as-zero.
pub fn analyzed_from_records(records: &[CapturedRecord]) -> Vec<AnalyzedRecord> {
    records
        .iter()
        .map(|record| {
            let ingest = &record.ingest;
            AnalyzedRecord {
                conversation_id: conversation_key(record),
                turn_index: ingest.turn_index as usize,
                start_ns: ingest.start_ns,
                end_ns: ingest.end_ns,
                admit_ns: ingest.admit_ns,
                first_token_ns: ingest.first_token_ns,
                input_tokens: ingest.tokens.input.unwrap_or(0),
                output_tokens: ingest.tokens.output_sequence_length().unwrap_or(0),
            }
        })
        .collect()
}

/// Compact labels checked against complete prefix digests, not chunk ordinals.
#[derive(Default)]
struct PrefixLabels(std::collections::BTreeMap<i64, [u8; 32]>);

impl PrefixLabels {
    fn label(&mut self, digest: [u8; 32]) -> i64 {
        let mut bytes = [0; 8];
        bytes.copy_from_slice(&digest[..8]);
        let mut label = i64::from_le_bytes(bytes);
        loop {
            match self.0.entry(label) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(digest);
                    return label;
                }
                std::collections::btree_map::Entry::Occupied(entry) if entry.get() == &digest => {
                    return label;
                }
                _ => label = label.wrapping_add(1),
            }
        }
    }
}

/// Hash ordered static bytes with their prefix, independent of store placement.
fn node_block_ids(
    graph: &GraphRecord,
    node: &LlmNode,
    store: &dyn aiperf_core::segment_store::SegmentStore,
    labels: &mut PrefixLabels,
) -> Result<Vec<i64>> {
    let mut ancestors = Vec::new();
    let mut next = Some(node.program);
    while let Some(id) = next {
        ancestors.push(id);
        next = graph.programs.node(id)?.prefix;
    }
    let mut ids = Vec::new();
    let mut prefix = blake3::Hasher::new();
    prefix.update(b"aiperf-analysis-static-prefix-v2\0");
    for id in ancestors.into_iter().rev() {
        for item in graph.programs.own_items(id)? {
            let (kind, bytes) = match item {
                PromptItem::Seg(view) | PromptItem::Patched { wire: view, .. } => {
                    (b"message".as_slice(), store.bytes(*view)?)
                }
                PromptItem::TokenIds(view) => (b"token-ids".as_slice(), store.bytes(*view)?),
                PromptItem::Transcript(handle) | PromptItem::TraceHashIds(handle) => {
                    prefix.update(store.canonical_id(*handle)?.as_bytes());
                    ids.push(labels.label(*prefix.finalize().as_bytes()));
                    continue;
                }
                PromptItem::Splice(_) => continue,
            };
            prefix.update(&(kind.len() as u64).to_le_bytes());
            prefix.update(kind);
            prefix.update(&(bytes.len() as u64).to_le_bytes());
            prefix.update(bytes);
            ids.push(labels.label(*prefix.finalize().as_bytes()));
        }
    }
    Ok(ids)
}

/// Map the compiled graph input's per-request structure into neutral
/// [`AnalyzedTurn`] observations — the ground truth on the graph `--dry-run`
/// path, where zero records are dispatched.
///
/// Each [`LlmNode`] across every trace plan becomes one turn: the conversation id
/// and turn index come from node metadata (falling back to the trace id / node
/// order), the input token count from `metadata["input_tokens"]`, the maximum
/// output budget from the node's generation cap ([`LlmNode::max_tokens`], falling
/// back to the recorded output token count), and the chained `block_ids` from the
/// node's ordered static bytes (see `node_block_ids`). Content-prefix digests,
/// rather than storage addresses, drive [`IdentitySource::HashIds`] reuse.
/// Dynamic replies are not known in this static projection.
///
/// Turns are emitted in arrival order (`metadata["arrival_offset_us"]` when
/// present) so the ideal-reuse pass — which seeds its cache from earlier requests
/// — observes prefixes before the turns that reuse them. The pure analysis's
/// later stable re-sort by record `start_ns` preserves this order when records
/// are empty.
///
/// [`IdentitySource::HashIds`]: aiperf_core::model::metrics::analysis::prefix_cache::IdentitySource::HashIds
pub fn analyzed_turns_from_graph_input(input: &GraphInputBundle) -> Result<Vec<AnalyzedTurn>> {
    let mut ordered: Vec<(u64, AnalyzedTurn)> = Vec::new();
    let mut labels = PrefixLabels::default();
    for program in &input.programs {
        let plan = &program.profiling;
        for (order, node) in plan.graph.nodes.values().enumerate() {
            let aiperf_core::model::graph::model::ExecutableGraphNode::Llm(node) = node else {
                continue;
            };
            let metadata = &node.metadata;
            let conversation_id = metadata
                .get("conversation_id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| plan.trace.id.clone());
            let turn_index = metadata
                .get("turn_index")
                .and_then(serde_json::Value::as_u64)
                .map_or(order, |value| value as usize);
            let input_tokens = metadata
                .get("input_tokens")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let max_output_tokens = node
                .max_tokens
                .map(|tokens| tokens as u64)
                .or_else(|| {
                    metadata
                        .get("recorded_output_tokens")
                        .and_then(serde_json::Value::as_u64)
                })
                .unwrap_or(0);
            let block_ids =
                node_block_ids(&plan.graph, node, input.segments.as_ref(), &mut labels)?;
            let block_ids = (!block_ids.is_empty()).then_some(block_ids);
            let arrival = metadata
                .get(aiperf_core::model::graph::input::ARRIVAL_OFFSET_US_METADATA)
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(order as u64);
            ordered.push((
                arrival,
                AnalyzedTurn {
                    conversation_id,
                    turn_index,
                    input_tokens,
                    max_output_tokens,
                    delay_ms: None,
                    block_ids,
                    system_handle: None,
                },
            ));
        }
    }
    // Stable sort by arrival so shared prefixes are introduced before the turns
    // that reuse them; ties keep trace/node emission order.
    ordered.sort_by_key(|(arrival, _)| *arrival);
    Ok(ordered.into_iter().map(|(_, turn)| turn).collect())
}

/// Derive neutral [`AnalyzedTurn`] observations from the captured record set.
///
/// One planned turn produces one record on the dry-run paths, and the captured
/// records carry the authoritative per-turn ISL (`tokens.input`) and requested
/// output cap. The maximum output budget prefers the request-declared cap
/// (`tokens.requested_output`) and falls back to the realized output sequence
/// length. `block_ids` and `system_handle` are left absent (see the module docs);
/// the analysis then falls back to length-structure identity synthesis.
///
/// This is the scheduled path's turn source ([`write_dataset_analysis_from_records`]);
/// the scheduled conversation source exposes no per-turn block hashes, so the
/// records are the ground truth there. The graph path instead reads the compiled
/// [`GraphInputBundle`]'s real segment handles through
/// [`analyzed_turns_from_graph_input`].
pub fn analyzed_turns_from_records(records: &[CapturedRecord]) -> Vec<AnalyzedTurn> {
    records
        .iter()
        .map(|record| {
            let ingest = &record.ingest;
            let max_output_tokens = ingest
                .tokens
                .requested_output
                .or_else(|| ingest.tokens.output_sequence_length())
                .unwrap_or(0);
            AnalyzedTurn {
                conversation_id: conversation_key(record),
                turn_index: ingest.turn_index as usize,
                input_tokens: ingest.tokens.input.unwrap_or(0),
                max_output_tokens,
                delay_ms: None,
                block_ids: None,
                system_handle: None,
            }
        })
        .collect()
}

/// Analyze the run and write `dataset_analysis.{txt,json,csv,html}` beside
/// [`DatasetAnalysisRequest::path`].
///
/// The parent directory of `req.path` is created if needed. Each artifact is a
/// distinct rendering of the same [`aiperf_core::model::metrics::analysis::DatasetAnalysis`]:
/// a console-table text report, pretty JSON, a stat-key CSV, and a self-contained
/// HTML single-page report.
pub fn write_dataset_analysis(
    req: &DatasetAnalysisRequest,
    records: &[CapturedRecord],
    input: &GraphInputBundle,
) -> Result<()> {
    let turns = analyzed_turns_from_graph_input(input)?;
    let analyzed_records = analyzed_from_records(records);
    let analysis = analyze(&turns, &analyzed_records, &req.options);
    write_analysis_artifacts(req, &analysis)
}

/// Analyze the run from the captured records alone and write
/// `dataset_analysis.{txt,json,csv,html}` beside [`DatasetAnalysisRequest::path`].
///
/// This is the scheduled-path entry point: the scheduled executor has no
/// [`GraphInputBundle`], so both the per-turn observations and the per-record
/// observations are derived from the retained [`CapturedRecord`] set (the ground
/// truth for a `--dry-run`; the requesting artifact forces the retain path so the
/// records are the full clean + errored set). The output is identical in shape to
/// [`write_dataset_analysis`].
pub fn write_dataset_analysis_from_records(
    req: &DatasetAnalysisRequest,
    records: &[CapturedRecord],
) -> Result<()> {
    let turns = analyzed_turns_from_records(records);
    let analyzed_records = analyzed_from_records(records);
    let analysis = analyze(&turns, &analyzed_records, &req.options);
    write_analysis_artifacts(req, &analysis)
}

/// Render the four dataset-analysis artifacts beside [`DatasetAnalysisRequest::path`].
///
/// The parent directory of `req.path` is created if needed. Each artifact is a
/// distinct rendering of the same [`aiperf_core::model::metrics::analysis::DatasetAnalysis`]:
/// a console-table text report, pretty JSON, a stat-key CSV, and a self-contained
/// HTML single-page report.
fn write_analysis_artifacts(
    req: &DatasetAnalysisRequest,
    analysis: &aiperf_core::model::metrics::analysis::DatasetAnalysis,
) -> Result<()> {
    if let Some(parent) = req.path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating dataset-analysis directory {}", parent.display()))?;
    }

    let txt_path = req.path.with_file_name("dataset_analysis.txt");
    let text = aiperf_results::export::analysis_txt::render_analysis_txt(analysis)
        .context("rendering dataset-analysis text")?;
    std::fs::write(&txt_path, text)
        .with_context(|| format!("writing dataset-analysis text {}", txt_path.display()))?;

    let json_path = req.path.with_file_name("dataset_analysis.json");
    aiperf_results::export::dataset_analysis::write_dataset_analysis_json(analysis, &json_path)
        .with_context(|| format!("writing dataset-analysis JSON {}", json_path.display()))?;

    let csv_path = req.path.with_file_name("dataset_analysis.csv");
    aiperf_results::export::dataset_analysis::write_dataset_analysis_csv(analysis, &csv_path)
        .with_context(|| format!("writing dataset-analysis CSV {}", csv_path.display()))?;

    let html_path = req.path.with_file_name("dataset_analysis.html");
    aiperf_results::export::analysis_html::write_dataset_analysis_html(analysis, &html_path)
        .with_context(|| format!("writing dataset-analysis HTML {}", html_path.display()))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::exchange::endpoint::Handle;
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use {
        aiperf_core::model::graph::input::GraphInputBundle,
        aiperf_core::model::graph::input::GraphInputMetadata,
    };
    use {
        aiperf_core::model::graph::model::ExecutableGraphNode,
        aiperf_core::model::graph::model::GraphRecord,
        aiperf_core::model::graph::model::GraphTracePlan,
        aiperf_core::model::graph::model::GraphTraceProgram,
        aiperf_core::model::graph::model::LlmNode, aiperf_core::model::graph::model::TraceRecord,
    };
    use {
        aiperf_core::model::metrics::Phase, aiperf_core::model::metrics::RecordIngest,
        aiperf_core::model::metrics::TokenCounts,
    };
    use {
        aiperf_core::model::metrics::captured::CapturedModelOutput,
        aiperf_core::model::metrics::captured::CapturedRecord,
    };
    use {
        aiperf_core::segment_store::LayeredSegmentBuilder, aiperf_core::segment_store::SegmentStore,
    };

    /// Build an `LlmNode` carrying the metadata and content-addressed prompt
    /// handles the graph-input analysis reads: conversation id, turn index, input
    /// token count, generation cap, and a chained handle run.
    fn llm_node(
        conversation: &str,
        turn: usize,
        isl: u64,
        osl: usize,
        program: aiperf_core::segment_store::program::ProgramId,
    ) -> LlmNode {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "conversation_id".into(),
            serde_json::Value::String(conversation.to_string()),
        );
        metadata.insert("turn_index".into(), serde_json::Value::from(turn));
        metadata.insert("input_tokens".into(), serde_json::Value::from(isl));
        metadata.insert(
            "arrival_offset_us".into(),
            serde_json::Value::from(turn as u64),
        );
        LlmNode {
            output: format!("{conversation}:{turn}_out"),
            streaming: true,
            inputs: Vec::new(),
            min_start_delay_us: None,
            max_tokens: Some(osl),
            program,
            request: None,
            recorded_assistant_response: None,
            current_turn_messages: None,
            metadata,
        }
    }

    /// Build a captured record with the fields the analysis consumes populated.
    fn captured(
        conversation: &str,
        turn: u32,
        start: i64,
        end: i64,
        isl: u64,
        osl: u64,
    ) -> CapturedRecord {
        let mut ingest = RecordIngest::minimal(start, end, Phase::Profiling);
        ingest.conversation_id = Some(conversation.to_string());
        ingest.turn_index = turn;
        ingest.admit_ns = Some(start);
        ingest.first_token_ns = Some(start + 1_000_000);
        ingest.set_token_arrivals(&[start + 1_000_000, start + 2_000_000]);
        ingest.tokens = TokenCounts {
            input: Some(isl),
            client_input: Some(isl),
            output: Some(osl),
            reasoning: None,
            requested_output: Some(osl),
            first_content_chunk_tokens: None,
            output_token_ids_count: None,
            server_error_input: None,
            uses_server_counts: false,
            first_content_chunk_explicit_empty: false,
        };
        CapturedRecord {
            uuid: uuid::Uuid::nil(),
            x_correlation_id: format!("{conversation}-{turn}"),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        }
    }

    /// A minimal graph bundle: one trace plan with two chained turns whose leading
    /// content-addressed handle is shared, so the graph-input analysis reports
    /// real hash-id prefix reuse.
    fn bundle() -> GraphInputBundle {
        use {
            aiperf_core::segment_store::program::ByteView,
            aiperf_core::segment_store::program::ProgramBuilder,
        };
        let mut store = LayeredSegmentBuilder::new();
        for index in 0..4 {
            let handle = store
                .intern_raw(bytes::Bytes::from(format!(
                    r#"{{"role":"user","content":"message-{index}"}}"#
                )))
                .unwrap();
            assert_eq!(handle, Handle::from_raw(index));
        }
        let mut builder = ProgramBuilder::default();
        let first = builder
            .node(
                None,
                &[
                    PromptItem::Seg(ByteView::new(&store, Handle::from_raw(1)).unwrap()),
                    PromptItem::Seg(ByteView::new(&store, Handle::from_raw(2)).unwrap()),
                ],
                64,
                0,
                &store,
            )
            .unwrap();
        let second = builder
            .node(
                Some(first),
                &[PromptItem::Seg(
                    ByteView::new(&store, Handle::from_raw(3)).unwrap(),
                )],
                32,
                0,
                &store,
            )
            .unwrap();
        let mut nodes = BTreeMap::new();
        // Turn 1 reuses turn 0's leading handle (1) — a byte-identical prefix.
        nodes.insert(
            "n0".to_string(),
            ExecutableGraphNode::Llm(llm_node("conv-a", 0, 64, 16, first)),
        );
        nodes.insert(
            "n1".to_string(),
            ExecutableGraphNode::Llm(llm_node("conv-a", 1, 96, 16, second)),
        );
        let graph = GraphRecord {
            nodes: nodes.into(),
            programs: builder.finish(),
            ..GraphRecord::default()
        };
        let programs = vec![GraphTraceProgram::static_graph(GraphTracePlan {
            graph,
            trace: TraceRecord {
                id: "conv-a".into(),
                graph_ref: None,
                initial_state: Default::default(),
            },
            arrival_offset_ns: None,
        })];
        GraphInputBundle {
            programs,
            segments: Arc::new(store.freeze().expect("fixture content store freezes"))
                as Arc<dyn SegmentStore>,
            metadata: GraphInputMetadata {
                format: "dag_jsonl".into(),
                root_count: 1,
                node_count: 2,
                warning_facts: Vec::new(),
            },
            concurrent_windows: None,
        }
    }

    #[test]
    fn writes_all_four_artifacts_with_cache_section() {
        let records = vec![
            captured("conv-a", 0, 0, 1_000_000_000, 64, 16),
            captured("conv-a", 1, 1_000_000_000, 2_000_000_000, 96, 16),
        ];
        let input = bundle();

        let dir = tempfile::tempdir().expect("tempdir");
        let req = DatasetAnalysisRequest {
            path: dir.path().join("dataset_analysis"),
            options: AnalysisOptions::default(),
        };

        write_dataset_analysis(&req, &records, &input).expect("write dataset analysis");

        for name in [
            "dataset_analysis.txt",
            "dataset_analysis.json",
            "dataset_analysis.csv",
            "dataset_analysis.html",
        ] {
            let path = dir.path().join(name);
            assert!(path.exists(), "expected {name} to be written");
        }

        // The bundle's real segment handles drive the hash-id identity path, so
        // the JSON carries the reuse hit-rate curve.
        let json =
            std::fs::read_to_string(dir.path().join("dataset_analysis.json")).expect("read json");
        assert!(
            json.contains("hit_rate"),
            "cache reuse hit_rate must be present"
        );
        assert!(!json.contains("NaN"), "no non-finite tokens in JSON");
    }

    #[test]
    fn captured_conversation_id_round_trips_through_the_raw_csv_artifact() {
        let hostile = "conv,\"1\"\r\n2";
        let records = vec![captured(hostile, 0, 0, 1_000_000_000, 64, 16)];
        let dir = tempfile::tempdir().expect("tempdir");
        let request = DatasetAnalysisRequest {
            path: dir.path().join("dataset_analysis"),
            options: AnalysisOptions {
                per_conversation: true,
                ..AnalysisOptions::default()
            },
        };
        write_dataset_analysis_from_records(&request, &records).expect("artifact boundary");
        let bytes = std::fs::read(dir.path().join("dataset_analysis.csv")).expect("CSV artifact");
        assert!(bytes.ends_with(b"\r\n"));
        for (index, &byte) in bytes.iter().enumerate() {
            if byte == b'\n' {
                assert!(index > 0 && bytes[index - 1] == b'\r', "bare LF at {index}");
            }
        }
        let mut reader = csv::Reader::from_reader(bytes.as_slice());
        let header = reader.headers().expect("CSV header");
        assert_eq!(header.len(), 15);
        assert_eq!(&header[0], "metric");
        let mut saw_conversation = false;
        for record in reader.records() {
            let record = record.expect("each artifact record has the header width");
            assert_eq!(record.len(), 15);
            if record[0] == format!("conv[{hostile}]_isl") {
                saw_conversation = true;
                assert_eq!(&record[1], "64");
                assert_eq!(&record[4], "64");
                assert_eq!(&record[14], "0");
            }
        }
        assert!(saw_conversation, "captured identity reaches CSV intact");
    }

    #[test]
    fn writes_four_artifacts_from_records_only() {
        // Scheduled path: no GraphInputBundle — both turns and records come from the
        // captured record set alone.
        let records = vec![
            captured("conv-a", 0, 0, 1_000_000_000, 64, 16),
            captured("conv-a", 1, 1_000_000_000, 2_000_000_000, 96, 16),
            captured("conv-b", 0, 0, 1_000_000_000, 64, 16),
        ];

        let dir = tempfile::tempdir().expect("tempdir");
        let req = DatasetAnalysisRequest {
            path: dir.path().join("dataset_analysis"),
            options: AnalysisOptions::default(),
        };

        write_dataset_analysis_from_records(&req, &records)
            .expect("write dataset analysis from records");

        for name in [
            "dataset_analysis.txt",
            "dataset_analysis.json",
            "dataset_analysis.csv",
            "dataset_analysis.html",
        ] {
            let path = dir.path().join(name);
            assert!(path.exists(), "expected {name} to be written");
        }

        let json =
            std::fs::read_to_string(dir.path().join("dataset_analysis.json")).expect("read json");
        assert!(
            json.contains("hit_rate"),
            "cache reuse hit_rate must be present"
        );
        assert!(!json.contains("NaN"), "no non-finite tokens in JSON");
    }

    #[test]
    fn prefix_labels_resolve_truncated_digest_collisions() {
        let mut labels = super::PrefixLabels::default();
        let first = [0; 32];
        let mut second = first;
        second[31] = 1;
        let first_label = labels.label(first);
        let second_label = labels.label(second);
        assert_ne!(first_label, second_label);
        assert_eq!(labels.label(first), first_label);
        assert_eq!(labels.label(second), second_label);
    }

    #[test]
    fn static_prefix_identity_ignores_chunk_placement_but_not_preceding_content() {
        use {
            aiperf_core::segment_store::program::ByteView,
            aiperf_core::segment_store::program::ProgramBuilder,
        };
        fn ids(padding: bool, leading: &[u8]) -> Vec<i64> {
            let mut store = LayeredSegmentBuilder::new();
            if padding {
                store.intern_raw(b"unrelated allocation").unwrap();
                store.new_layer().unwrap();
            }
            let first = store.intern_raw(leading).unwrap();
            let last = store
                .intern_raw(br#"{"role":"user","content":"same-tail"}"#)
                .unwrap();
            let mut programs = ProgramBuilder::new();
            let root = programs
                .node(
                    None,
                    &[
                        PromptItem::Seg(ByteView::new(&store, first).unwrap()),
                        PromptItem::Seg(ByteView::new(&store, last).unwrap()),
                    ],
                    0,
                    0,
                    &store,
                )
                .unwrap();
            let snapshot = store.freeze_with_programs(&mut programs).unwrap();
            let graph = GraphRecord {
                programs: snapshot.programs,
                ..GraphRecord::default()
            };
            super::node_block_ids(
                &graph,
                &llm_node("fixture", 0, 0, 0, root),
                snapshot.store.as_ref(),
                &mut super::PrefixLabels::default(),
            )
            .unwrap()
        }
        let first = ids(false, br#"{"role":"user","content":"first"}"#);
        assert_eq!(first, ids(true, br#"{"role":"user","content":"first"}"#));
        let changed = ids(false, br#"{"role":"user","content":"different"}"#);
        assert_ne!(first[0], changed[0]);
        assert_ne!(
            first[1], changed[1],
            "same tail under a different prefix must not alias"
        );
    }

    #[test]
    fn graph_input_turns_carry_isl_cap_and_chained_hash_block_ids() {
        let input = bundle();
        let turns = analyzed_turns_from_graph_input(&input).unwrap();
        assert_eq!(turns.len(), 2);
        // Emitted in arrival order (turn 0 before turn 1).
        assert_eq!(turns[0].turn_index, 0);
        assert_eq!(turns[0].input_tokens, 64);
        assert_eq!(turns[0].max_output_tokens, 16);
        let first = turns[0].block_ids.as_ref().unwrap();
        let second = turns[1].block_ids.as_ref().unwrap();
        assert_eq!(first.len(), 2);
        assert_eq!(second.len(), 3);
        assert_eq!(first, &second[..2]);
        assert_ne!(second[0], second[1]);
        assert_ne!(second[1], second[2]);

        // Content prefixes, not address ordinals, drive the HashIds reuse path.
        let analysis = analyze(&turns, &[], &AnalysisOptions::default());
        let cache = analysis
            .cache
            .expect("cache section from hash-id block ids");
        assert_eq!(
            cache.identity_source,
            aiperf_core::model::metrics::analysis::prefix_cache::IdentitySource::HashIds
        );
        // Turn 1 reuses turn 0's two leading blocks (ids 1 and 2).
        assert_eq!(cache.ideal.cached_blocks, 2);
    }

    #[test]
    fn record_mapping_preserves_tokens_and_timing() {
        let records = vec![captured("c", 3, 10, 20, 42, 7)];
        let mapped = analyzed_from_records(&records);
        assert_eq!(mapped.len(), 1);
        assert_eq!(mapped[0].conversation_id, "c");
        assert_eq!(mapped[0].turn_index, 3);
        assert_eq!(mapped[0].input_tokens, 42);
        assert_eq!(mapped[0].output_tokens, 7);
        assert_eq!(mapped[0].admit_ns, Some(10));
    }

    #[test]
    fn record_mapping_synthesizes_zero_and_preserves_nonzero_count_precedence() {
        let with_counts = |conversation,
                           input: Option<u64>,
                           output: Option<u64>,
                           reasoning: Option<u64>,
                           requested_output: Option<u64>| {
            let mut record = captured(conversation, 0, 10, 20, 0, 0);
            record.ingest.tokens.input = input;
            record.ingest.tokens.output = output;
            record.ingest.tokens.reasoning = reasoning;
            record.ingest.tokens.requested_output = requested_output;
            record
        };
        let records = vec![
            // No measurements: both record lengths and the turn budget synthesize zero.
            with_counts("absent", None, None, None, None),
            // Measured zero lengths collapse to the same emitted values; a nonzero
            // requested cap remains authoritative for the planned turn.
            with_counts("zero", Some(0), Some(0), None, Some(17)),
            // Nonzero controls discriminate output + reasoning from either operand
            // alone. The cap is below realized OSL to reject a max() fallback too.
            with_counts("nonzero", Some(41), Some(11), Some(5), Some(13)),
            // Reasoning alone supplies OSL and the fallback planned-turn budget.
            with_counts("reasoning", Some(19), None, Some(7), None),
            // An absent realized OSL must not borrow the nonzero requested cap for
            // the record's output, even though the cap still owns the turn budget.
            with_counts("pre-transport", Some(23), None, None, Some(31)),
            // A present zero cap stays authoritative even when realized OSL is positive.
            with_counts("zero-cap", Some(29), Some(3), Some(2), Some(0)),
        ];

        let mapped = analyzed_from_records(&records);
        let lengths: Vec<_> = mapped
            .iter()
            .map(|record| (record.input_tokens, record.output_tokens))
            .collect();
        assert_eq!(
            lengths,
            [(0, 0), (0, 0), (41, 16), (19, 7), (23, 0), (29, 5)]
        );

        let turns = analyzed_turns_from_records(&records);
        let lengths_and_budgets: Vec<_> = turns
            .iter()
            .map(|turn| (turn.input_tokens, turn.max_output_tokens))
            .collect();
        assert_eq!(
            lengths_and_budgets,
            [(0, 0), (0, 17), (41, 13), (19, 7), (23, 31), (29, 0)]
        );
    }

    #[test]
    fn per_conversation_flag_controls_breakdown_emission() {
        // Two conversations so a per-conversation breakdown is non-trivial.
        let records = vec![
            captured("conv-a", 0, 0, 1_000_000_000, 64, 16),
            captured("conv-a", 1, 1_000_000_000, 2_000_000_000, 96, 16),
            captured("conv-b", 0, 0, 1_000_000_000, 32, 8),
        ];

        // Flag off (default): no per-conversation section.
        let off = aiperf_core::model::metrics::analysis::analyze(
            &analyzed_turns_from_records(&records),
            &analyzed_from_records(&records),
            &AnalysisOptions::default(),
        );
        assert!(
            off.conversations.is_none(),
            "breakdown must be absent unless requested"
        );

        // Flag on: one summary per distinct conversation, each carrying its own
        // length distribution and turn count.
        let on = aiperf_core::model::metrics::analysis::analyze(
            &analyzed_turns_from_records(&records),
            &analyzed_from_records(&records),
            &AnalysisOptions {
                per_conversation: true,
                ..AnalysisOptions::default()
            },
        );
        let conversations = on.conversations.expect("breakdown requested");
        assert_eq!(conversations.len(), 2, "one summary per conversation");
        assert_eq!(conversations[0].conversation_id, "conv-a");
        assert_eq!(conversations[0].turns, 2);
        assert_eq!(conversations[1].conversation_id, "conv-b");
        assert_eq!(conversations[1].turns, 1);
        // conv-b's ISL sum (32) is scoped to conv-b alone, not the dataset total.
        let isl = conversations[1].lengths.isl.as_ref().expect("isl summary");
        assert_eq!(isl.sum, 32.0);
    }
}
