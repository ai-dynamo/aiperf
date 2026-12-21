// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cold-process Mooncake load/preparation and exhaustive byte-parity witness.
//!
//! Usage: mooncake_load_proof <trace.jsonl> <native-tokenizer-directory> [max_rows]
//! Add --full-trace to require the complete corpus and --performance-only to exclude
//! reference retention, export-only authored programs, and parity traversal from
//! the measured process. Parity mode prepares authored programs and compares them
//! with the uncompiled reference, rather than comparing two fallback formatters.
//! --prompt-manifest <path> records generated user-text fingerprints separately.
//! With --performance-only, --prompt-bytes-stdout also streams literal UTF-8 after
//! READY and AIPERF_PROMPT_V1\n: little-endian u32 key length, u64 text length,
//! u64 token count, key bytes, text bytes; zero key length and u64 turn count end it.
//! Run in a fresh process with an empty application cache. External measurement
//! owns page-cache controls and lifetime process-tree PSS sampling. Parity runs
//! after READY, captures identical deterministic replies on both sides, and
//! compares every authored/profiling body and first-turn warmup body against the
//! uncompiled production formatter. This is
//! Rust compiled/structural parity, not an independent Python oracle.
//! --parity-jobs <1..32> bounds parallel 256-turn ranges (default 4). Every range
//! replays its exact reply prefix without rendering it. The v2 digest combines
//! ordered range transcripts; literal body equality remains the acceptance check.

use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use aiperf_core::endpoints::{
    EndpointRegistry, RawEndpointConfig, ShapeLowerer, TurnMessageLowerer,
};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::NativeTiktokenTokenizer;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::request::{ConversationSession, EndpointRequestMaterializer};
use aiperf_workloads::dataset::runtime_dataset::ResidentDatasetView;
use aiperf_workloads::dataset::synthesis::prompt::CorpusPromptGeneratorFactory;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

const MODEL: &str = "moonshotai/Kimi-K3";
const FULL_TRACE_TURNS: usize = 349149;

fn compare(
    actual: &[u8],
    expected: &[u8],
    digest: &mut Sha256,
    context: &str,
) -> anyhow::Result<()> {
    if actual != expected {
        let first_difference = actual
            .iter()
            .zip(expected)
            .position(|(left, right)| left != right)
            .unwrap_or(actual.len().min(expected.len()));
        anyhow::bail!(
            "byte parity failed: {context}; actual={} expected={} first_difference={first_difference}",
            actual.len(),
            expected.len()
        );
    }
    digest.update((context.len() as u64).to_le_bytes());
    digest.update(context.as_bytes());
    digest.update((actual.len() as u64).to_le_bytes());
    digest.update(actual);
    Ok(())
}

fn generated_user_text(wire: &[u8]) -> anyhow::Result<String> {
    let mut body: serde_json::Value = serde_json::from_slice(wire)?;
    let messages = body
        .get_mut("messages")
        .and_then(serde_json::Value::as_array_mut)
        .ok_or_else(|| anyhow::anyhow!("missing generated message array"))?;
    anyhow::ensure!(
        messages.len() == 1 && messages[0]["role"] == "user",
        "expected one generated user message"
    );
    let content = messages[0]
        .get_mut("content")
        .ok_or_else(|| anyhow::anyhow!("generated user content is not text"))?;
    match content.take() {
        serde_json::Value::String(text) => Ok(text),
        _ => anyhow::bail!("generated user content is not text"),
    }
}

fn write_prompt_bytes(
    output: &mut dyn Write,
    key: &str,
    text: &str,
    tokens: u64,
) -> anyhow::Result<()> {
    let key_length = u32::try_from(key.len())?;
    anyhow::ensure!(key_length != 0, "empty prompt stream key");
    output.write_all(&key_length.to_le_bytes())?;
    output.write_all(&u64::try_from(text.len())?.to_le_bytes())?;
    output.write_all(&tokens.to_le_bytes())?;
    output.write_all(key.as_bytes())?;
    output.write_all(text.as_bytes())?;
    Ok(())
}

fn write_prompt_manifest(
    dataset: Arc<aiperf_workloads::dataset::Dataset>,
    endpoint: &dyn aiperf_core::endpoints::PreparedEndpoint,
    path: &Path,
    bytes_stdout: bool,
) -> anyhow::Result<()> {
    let mut byte_output =
        bytes_stdout.then(|| BufWriter::with_capacity(64 * 1024, std::io::stdout().lock()));
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut output = BufWriter::new(file);
    serde_json::to_writer(
        &mut output,
        &serde_json::json!({
            "type": "manifest_header", "model": MODEL, "seed": 42, "block_size": 128,
            "expected_turns": dataset.metadata().total_turn_count,
            "scope": "generated user-text UTF-8 bytes; trace and executable identity in driver inputs.json",
        }),
    )?;
    output.write_all(b"\n")?;
    if let Some(bytes) = byte_output.as_mut() {
        bytes.write_all(b"AIPERF_PROMPT_V1\n")?;
    }
    let mut checked = 0_usize;
    let view = ResidentDatasetView::full(Arc::clone(&dataset));
    for conversation in dataset.conversations() {
        let mut session =
            ConversationSession::from_view(view.clone(), conversation.session_id.clone())?;
        for (index, turn) in conversation.turns.iter().enumerate() {
            session.advance_to(index)?;
            let wire = session
                .materialize_authored_input_prepared(endpoint, MODEL)?
                .to_wire()?;
            let text = generated_user_text(&wire)?;
            let text_byte_length = text.len();
            let sha256 = format!("{:x}", Sha256::digest(text.as_bytes()));
            let key = format!("{}:{index}", conversation.session_id.as_str());
            let token_count = turn
                .input_tokens
                .ok_or_else(|| anyhow::anyhow!("missing generated token count"))?;
            serde_json::to_writer(
                &mut output,
                &serde_json::json!({
                    "type": "turn", "key": key,
                    "session_id": conversation.session_id.as_str(), "turn_index": index,
                    "token_count": token_count, "text_byte_length": text_byte_length, "sha256": sha256,
                }),
            )?;
            output.write_all(b"\n")?;
            if let Some(bytes) = byte_output.as_mut() {
                write_prompt_bytes(bytes, &key, &text, token_count)?;
            }
            checked += 1;
        }
    }
    anyhow::ensure!(
        checked == dataset.metadata().total_turn_count,
        "incomplete prompt manifest"
    );
    serde_json::to_writer(
        &mut output,
        &serde_json::json!({"type": "summary", "checked_turns": checked}),
    )?;
    output.write_all(b"\n")?;
    output.flush()?;
    if let Some(bytes) = byte_output.as_mut() {
        bytes.write_all(&0_u32.to_le_bytes())?;
        bytes.write_all(&u64::try_from(checked)?.to_le_bytes())?;
        bytes.flush()?;
    }
    let summary = serde_json::json!({"path": path, "checked_turns": checked});
    if bytes_stdout {
        eprintln!("PROMPT_MANIFEST {summary}");
    } else {
        println!("PROMPT_MANIFEST {summary}");
    }
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> anyhow::Result<()> {
    let started = Instant::now();
    let mut full_trace = false;
    let mut performance_only = false;
    let mut prompt_manifest = None;
    let mut prompt_bytes_stdout = false;
    let mut parity_jobs = 4_usize;
    let mut has_options = true;
    let mut positional = Vec::new();
    let mut arguments = std::env::args().skip(1);
    while let Some(value) = arguments.next() {
        match value.as_str() {
            "--" if has_options => has_options = false,
            "--full-trace" if has_options => full_trace = true,
            "--performance-only" if has_options => performance_only = true,
            "--prompt-bytes-stdout" if has_options => prompt_bytes_stdout = true,
            "--parity-jobs" if has_options => {
                parity_jobs = arguments
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing parity worker count"))?
                    .parse()?;
                anyhow::ensure!(
                    (1..=32).contains(&parity_jobs),
                    "parity worker count must be 1..=32"
                );
            }
            "--prompt-manifest" if has_options => {
                anyhow::ensure!(prompt_manifest.is_none(), "duplicate prompt manifest path");
                prompt_manifest =
                    Some(PathBuf::from(arguments.next().ok_or_else(|| {
                        anyhow::anyhow!("missing prompt manifest path")
                    })?));
            }
            flag if has_options && flag.starts_with("--") => {
                anyhow::bail!("unknown option: {flag}")
            }
            _ => positional.push(value),
        }
    }
    let mut args = positional.into_iter();
    let trace = PathBuf::from(
        args.next()
            .ok_or_else(|| anyhow::anyhow!("missing trace"))?,
    );
    let tokenizer_path = PathBuf::from(
        args.next()
            .ok_or_else(|| anyhow::anyhow!("missing native tokenizer directory"))?,
    );
    let max_rows = args
        .next()
        .map(|value| value.parse::<usize>())
        .transpose()?;
    anyhow::ensure!(args.next().is_none(), "unexpected extra argument");
    anyhow::ensure!(
        !full_trace || max_rows.is_none(),
        "full-trace proof forbids a row limit"
    );
    anyhow::ensure!(
        !prompt_bytes_stdout || (performance_only && prompt_manifest.is_some()),
        "prompt byte stream requires --performance-only and --prompt-manifest"
    );
    let tokenizer = NativeTiktokenTokenizer::from_directory(&tokenizer_path)?;
    let mut compose = ComposeConfig::new(MODEL, RngRoot::new(Some(42)));
    compose
        .format_options
        .insert("block_size".into(), 128.into());
    compose.inline_message_lowerer = ShapeLowerer::for_descriptor_id("chat")
        .map(|lowerer| Arc::new(lowerer) as Arc<dyn TurnMessageLowerer>);
    compose.prompt_generator =
        Arc::new(CorpusPromptGeneratorFactory::default().prepare(&tokenizer)?);
    let mut load = LoadConfig::new(DatasetSource::Path(trace));
    load.max_rows = max_rows;
    let mut dataset = LoaderRegistry::with_core_formats()?
        .build_dataset(Some("mooncake_trace"), &load, &compose, &tokenizer)
        .await?;
    let load_seconds = started.elapsed().as_secs_f64();
    dataset.log_preparation_census("proof-composed");
    // The reference shares immutable composed owners, but has no bound programs.
    let reference = (!performance_only).then(|| Arc::new(dataset.clone()));
    let endpoint = EndpointRegistry::builtin()?.prepare(
        &RegistryId::new("chat")?,
        RawEndpointConfig {
            streaming: true,
            use_server_token_count: true,
            extra: Some(serde_json::Map::from_iter([(
                "ignore_eos".into(),
                true.into(),
            )])),
            ..Default::default()
        },
    )?;
    if performance_only {
        dataset = dataset.without_authored_input_programs();
    }
    dataset.lower_programs(endpoint.as_ref(), MODEL)?;
    let ready_seconds = started.elapsed().as_secs_f64();
    let conversations = dataset.conversations().len();
    let turns: usize = dataset
        .conversations()
        .iter()
        .map(|row| row.turns.len())
        .sum();
    anyhow::ensure!(
        !full_trace || turns == FULL_TRACE_TURNS,
        "expected {FULL_TRACE_TURNS} full-trace turns, found {turns}"
    );
    println!(
        "READY {}",
        serde_json::json!({
            "load_seconds": load_seconds, "ready_seconds": ready_seconds,
            "conversations": conversations, "turns": turns,
            "full_trace": full_trace, "performance_only": performance_only,
            "scope": "tokenizer + corpus + load + composition + resident endpoint preparation",
        })
    );
    std::io::Write::flush(&mut std::io::stdout())?;
    let dataset = Arc::new(dataset);
    if let Some(path) = prompt_manifest.as_deref() {
        write_prompt_manifest(
            Arc::clone(&dataset),
            endpoint.as_ref(),
            path,
            prompt_bytes_stdout,
        )?;
    }
    let Some(reference) = reference else {
        return Ok(());
    };
    let actual_view = ResidentDatasetView::full(Arc::clone(&dataset));
    let expected_view = ResidentDatasetView::full(Arc::clone(&reference));
    let ranges: Vec<_> = dataset
        .conversations()
        .iter()
        .enumerate()
        .flat_map(|(position, conversation)| {
            (0..conversation.turns.len())
                .step_by(256)
                .map(move |start| (position, start, (start + 256).min(conversation.turns.len())))
        })
        .collect();
    let completed = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<(usize, usize, usize, [u8; 32])> = rayon::ThreadPoolBuilder::new()
        .num_threads(parity_jobs)
        .build()?
        .install(|| {
            ranges
                .par_iter()
                .map(|&(position, start, end)| -> anyhow::Result<_> {
                    let conversation = &dataset.conversations()[position];
                    let mut digest = Sha256::new();
                    let mut checked = 0_usize;
                    let mut vectored_bodies = 0_usize;
                    let mut nonvectored_bodies = 0_usize;
                    let mut actual = ConversationSession::from_view(
                        actual_view.clone(),
                        conversation.session_id.clone(),
                    )?;
                    let mut expected = ConversationSession::from_view(
                        expected_view.clone(),
                        conversation.session_id.clone(),
                    )?;
                    // Replay exact reply state before the range, without rendering prefix bodies.
                    for index in 0..end {
                        actual.advance_to(index)?;
                        expected.advance_to(index)?;
                        if index >= start {
                            let context = format!("{}:{index}", conversation.session_id.as_str());
                            compare(
                                &actual
                                    .materialize_authored_input_prepared(endpoint.as_ref(), MODEL)?
                                    .to_wire()?,
                                &expected
                                    .materialize_authored_input_prepared(endpoint.as_ref(), MODEL)?
                                    .to_wire()?,
                                &mut digest,
                                &format!("authored:{context}"),
                            )?;
                            for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
                                if index != 0 && phase == CreditPhase::Warmup {
                                    continue;
                                }
                                let render = |session: &ConversationSession| {
                                    session.materialize_prepared(
                                        &EndpointRequestMaterializer,
                                        endpoint.as_ref(),
                                        MODEL,
                                        phase,
                                        &Overrides::new(),
                                        None,
                                    )
                                };
                                let left = render(&actual)?;
                                let right = render(&expected)?;
                                // Compiled emission coalesces past the writev slice budget;
                                // a contiguous body does not imply structural formatting.
                                if matches!(
                                    &left.body,
                                    aiperf_core::segment_store::body_plan::RequestBody::Views(_)
                                ) {
                                    vectored_bodies += 1;
                                } else {
                                    nonvectored_bodies += 1;
                                }
                                anyhow::ensure!(
                                    left.input_tokens == right.input_tokens,
                                    "token counts differ: {context}"
                                );
                                compare(
                                    &left.body.to_wire()?,
                                    &right.body.to_wire()?,
                                    &mut digest,
                                    &format!("{phase:?}:{context}"),
                                )?;
                            }
                            checked += 1;
                        }
                        if actual.should_capture_response() && index + 1 < conversation.turns.len()
                        {
                            let mut reply = aiperf_core::endpoints::models::Turn {
                                raw_messages: Some(vec![serde_json::json!({
                                    "role": "assistant", "content": "deterministic proof reply"
                                })]),
                                ..Default::default()
                            };
                            reply.lowered = Some(
                                ShapeLowerer::for_descriptor_id("chat")
                                    .ok_or_else(|| {
                                        anyhow::anyhow!("chat message lowerer is unavailable")
                                    })?
                                    .lower_turn(&reply)?,
                            );
                            actual.capture_response(reply.clone(), 3, Some(0))?;
                            expected.capture_response(reply, 3, Some(0))?;
                        }
                    }
                    let done = completed.fetch_add(checked, std::sync::atomic::Ordering::Relaxed)
                        + checked;
                    if end - start == 256 || done == turns {
                        eprintln!("PARITY_PROGRESS checked={done} total={turns}");
                    }
                    Ok((
                        checked,
                        vectored_bodies,
                        nonvectored_bodies,
                        digest.finalize().into(),
                    ))
                })
                .collect::<anyhow::Result<Vec<_>>>()
        })?;
    let mut digest = Sha256::new();
    let mut checked = 0_usize;
    let mut vectored_bodies = 0_usize;
    let mut nonvectored_bodies = 0_usize;
    // Indexed Rayon collection retains authored range order, independently of scheduling.
    for ((position, start, end), (count, vectored, nonvectored, hash)) in ranges.iter().zip(results)
    {
        digest.update((*position as u64).to_le_bytes());
        digest.update((*start as u64).to_le_bytes());
        digest.update((*end as u64).to_le_bytes());
        digest.update(hash);
        checked += count;
        vectored_bodies += vectored;
        nonvectored_bodies += nonvectored;
    }
    anyhow::ensure!(checked == turns, "incomplete parity traversal");
    anyhow::ensure!(
        vectored_bodies > 0,
        "parity traversal exercised no vectored programs"
    );
    println!(
        "PARITY {}",
        serde_json::json!({
            "checked_turns": checked, "warmup_bodies": conversations,
            "vectored_bodies": vectored_bodies, "nonvectored_bodies": nonvectored_bodies,
            "body_sha256": format!("{:x}", digest.finalize()),
            "digest_layout": "v2 ordered 256-turn range transcript digests; literal equality checked before hashing",
            "parity_jobs": parity_jobs, "ranges": ranges.len(),
            "parity_seconds": started.elapsed().as_secs_f64() - ready_seconds,
            "comparison": "exact bytes against uncompiled production formatter; not Python oracle",
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{generated_user_text, write_prompt_bytes};

    #[test]
    fn prompt_projection_preserves_unescaped_user_text_and_rejects_other_shapes() {
        let text = "quotes: \"\\; newline:\n雪";
        let wire = serde_json::to_vec(&serde_json::json!({
            "messages": [{"role": "user", "content": text}],
        }))
        .unwrap();
        assert_eq!(generated_user_text(&wire).unwrap(), text);
        for body in [
            serde_json::json!({"messages": []}),
            serde_json::json!({"messages": {}}),
            serde_json::json!({"messages": [{"role": "user", "content": []}]}),
            serde_json::json!({
                "messages": [{"role": "assistant", "content": "reply"}],
            }),
        ] {
            assert!(generated_user_text(&serde_json::to_vec(&body).unwrap()).is_err());
        }
    }

    #[test]
    fn prompt_frames_use_little_endian_lengths_and_literal_utf8() {
        let mut output = Vec::new();
        write_prompt_bytes(&mut output, "s:0", "雪\n", 258).unwrap();
        assert_eq!(
            output,
            [
                3, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 0, b's', b':', b'0', 0xe9,
                0x9b, 0xaa, b'\n',
            ]
        );
        assert!(write_prompt_bytes(&mut Vec::new(), "", "text", 1).is_err());
    }
}
