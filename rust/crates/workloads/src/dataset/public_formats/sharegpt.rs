// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! ShareGPT dataset format implementation.

use crate::dataset::dataset_timing::DatasetLoadTimingRecorder;
use crate::dataset::error::{DatasetError, Result};
use crate::dataset::huggingface::{load_public_rows_capped, load_public_rows_capped_typed};
use crate::dataset::loader::file::read_plain_file;
use crate::dataset::loader::{
    DatasetLoader, DatasetProbe, DatasetSource, LoadConfig, RawRow, RowOrigin, SharegptMessage,
    SharegptRole, SharegptRow, TypedRowDecoder, TypedRowPayload, trim_jsonl_line_utf8,
    universal_jsonl_lines,
};
use crate::dataset::loaders::compose::{
    ComposeConfig, Composer, SessionIdGenerator, encode_texts_in_order,
    warn_on_short_conversation_cap,
};
use crate::dataset::model::{ContentGroup, Conversation, Turn};
use crate::dataset::public_formats::support::{
    ShareGptPairs, TokenBudget, ValidatedIgnored, drain_map, drain_seq, sharegpt_pairs,
    sharegpt_pairs_owned, source_yields_authored_rows, uses_jsonl_framing,
    with_public_download_context,
};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::TokenizerError;
use aiperf_core::rng::namespace::DATASET_LOADER_SHAREGPT;
use aiperf_core::segment_store::{LayeredSegmentBuilder, MediaKind};
use async_trait::async_trait;
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use smallvec::{SmallVec, smallvec};
use std::borrow::Cow;
use std::path::Path;

/// Texts per tokenizer batch, which is also the bound on resident encoded token
/// vectors: a batch is encoded and handed out before the next one is built, so
/// only one batch's vectors are alive at a time.
pub(super) const SHAREGPT_TOKENIZER_BATCH_SIZE: usize = 4096;

/// Selects how the ShareGPT composer states its corpus total to the tokenizer.
///
/// @env type: u8 (0, 1, or 2)
/// @env default: const
/// @env description: Selects how the ShareGPT composer states its corpus total to the tokenizer before encoding. `1` (or unset) is the production default: publish only when the caller's own pool can repay the walk, with a bound that scales with the pool width. `2` is measurement only: publish on the serial break-even regardless of pool width, so the publication's effect on a wide host can be measured. `0` suppresses publication entirely, the control leg. The read is silently lenient: any other value, including a non-Unicode one, falls back to `1` without a diagnostic. Both legs run the same executable, so no code layout differs between them.
const SHAREGPT_PUBLISH_ENCODE_PATH_ENV: &str = "AIPERF_SHAREGPT_PUBLISH_ENCODE_PATH";
const DEFAULT_SHAREGPT_PUBLISH_ENCODE_PATH: u8 = 1;

/// How this build states its corpus total to the tokenizer before encoding.
///
/// `AIPERF_SHAREGPT_PUBLISH_ENCODE_PATH` selects the mode; the process loads a
/// dataset once, so the choice is made once per compose.
///
/// * unset or `1` — the production default: publish only when the caller's own
///   pool can repay the walk ([`TextTokenizer::prepare_batch_for`], whose bound
///   scales with the pool width).
/// * `2` — measurement only: publish on the serial break-even regardless of the
///   pool width, so the publication's effect on a wide host can be measured.
/// * `0` — suppress entirely, the control leg.
///
/// Both legs run the same executable, so no code layout differs between them.
fn sharegpt_publish_mode() -> u8 {
    match aiperf_core::env::read_raw_os(SHAREGPT_PUBLISH_ENCODE_PATH_ENV) {
        Some(value) if value.as_os_str() == "0" => 0,
        Some(value) if value.as_os_str() == "2" => 2,
        _ => DEFAULT_SHAREGPT_PUBLISH_ENCODE_PATH,
    }
}

/// One row's authored prompt/completion pairs, borrowed from its JSON.
///
/// ShareGPT preserves each `value` byte-for-byte: neither branch strips
/// `<image>` markers nor trims text, and both strings must be nonempty.
/// The `hf_conversation` extractor has separate normalization rules.
///
/// Literal markers, padding and whitespace-only nonempty values reach the
/// tokenizer and affect token counts, completion budgets and length filters.
/// `TokenBudget::pair_ok` rejects the whole row on the first failing pair,
/// including a whitespace-only pair outside the configured token bounds.
///
/// Rows with at most two usable pairs remain inline; longer conversations
/// spill their pair list to the heap.
type ExtractedShareGptRows<'a> = Vec<Option<ShareGptPairs<'a>>>;
/// One admitted pair's prompt and the two already-measured token counts.
///
/// The prompt stays borrowed from the extracted row until it is interned — the
/// extracted text is always `Cow::Borrowed` because ShareGPT keeps the authored
/// `value` verbatim and never rewrites it — and the completion text is only ever
/// tokenized for its length, so neither text is copied here.
type PreparedShareGptPair<'a> = (Cow<'a, str>, u32, u32);
type PreparedShareGptRows<'a> = Vec<Option<SmallVec<[PreparedShareGptPair<'a>; 2]>>>;

/// One corpus's encoded token vectors, in corpus order, produced one bounded
/// batch at a time.
///
/// Flattening the corpus into a single batch list keeps every prompt and
/// completion vector alive until interning starts — four bytes per token for
/// the whole corpus at once, which is hundreds of megabytes on a large
/// ShareGPT file. This cursor pulls texts in corpus order instead and retains
/// only the vectors of the batch it is currently handing out, so resident
/// encoding state is bounded by [`SHAREGPT_TOKENIZER_BATCH_SIZE`] texts rather
/// than by the number of rows.
///
/// Batch boundaries are unchanged: a batch still closes after the same number
/// of texts, in the same order (each row's prompts and completions, row by
/// row), so every text is encoded in a deterministic batch position.
struct ShareGptTokenStream<'r, 'b, 't> {
    rows: &'r ExtractedShareGptRows<'b>,
    tokenizer: &'t dyn TextTokenizer,
    /// The composer's total-aware batch decision, taken once after it stated
    /// the corpus total to the tokenizer's preparation seam. The stream does
    /// not re-ask, so the decision has a single owner and cannot drift from
    /// the preparation that produced it.
    batch_encode: bool,
    /// Row, pair within the row, and whether the prompt half was just taken.
    row: usize,
    pair: usize,
    is_completion: bool,
    texts: Vec<&'r str>,
    encoded: std::vec::IntoIter<Vec<u32>>,
    is_finished: bool,
}

impl<'r, 'b, 't> ShareGptTokenStream<'r, 'b, 't> {
    fn new(
        rows: &'r ExtractedShareGptRows<'b>,
        tokenizer: &'t dyn TextTokenizer,
        batch_encode: bool,
    ) -> Self {
        Self {
            rows,
            tokenizer,
            batch_encode,
            row: 0,
            pair: 0,
            is_completion: false,
            texts: Vec::with_capacity(SHAREGPT_TOKENIZER_BATCH_SIZE),
            encoded: Vec::new().into_iter(),
            is_finished: false,
        }
    }

    /// The next text in corpus order: a pair's prompt, then its completion.
    fn next_text(&mut self) -> Option<&'r str> {
        let rows = self.rows;
        while let Some(row) = rows.get(self.row) {
            let Some(pairs) = row else {
                self.row += 1;
                self.pair = 0;
                continue;
            };
            let Some((prompt, completion)) = pairs.get(self.pair) else {
                self.row += 1;
                self.pair = 0;
                continue;
            };
            if self.is_completion {
                self.is_completion = false;
                self.pair += 1;
                return Some(completion.as_ref());
            }
            self.is_completion = true;
            return Some(prompt.as_ref());
        }
        None
    }

    /// The next encoded vector, encoding one batch when the current one is spent.
    fn next_tokens(&mut self) -> Result<Option<Vec<u32>>> {
        loop {
            if let Some(tokens) = self.encoded.next() {
                return Ok(Some(tokens));
            }
            if self.is_finished {
                return Ok(None);
            }
            self.texts.clear();
            while self.texts.len() < SHAREGPT_TOKENIZER_BATCH_SIZE {
                match self.next_text() {
                    Some(text) => self.texts.push(text),
                    None => break,
                }
            }
            if self.texts.is_empty() {
                self.is_finished = true;
                return Ok(None);
            }
            let expected = self.texts.len();
            // A text's ids do not depend on any other text, so a backend whose
            // batch entry point is its fast path encodes the whole chunk
            // through the shared ordered helper. The decision is total-aware
            // and already taken by the composer: a cold backend reports no
            // short-batch preference but does prefer the batch once the whole
            // corpus repays the rayon spawn, and the composer stated that
            // total before this stream started. A backend that does not prefer
            // the batch for that total stays on the serial per-text loop, and
            // the two paths produce identical ids.
            let mut encoded = Vec::with_capacity(expected);
            if self.batch_encode {
                for item in encode_texts_in_order(self.tokenizer, &self.texts) {
                    encoded.push(item?);
                }
            } else {
                for &text in &self.texts {
                    encoded.push(self.tokenizer.encode(text)?);
                }
            }
            let actual = encoded.len();
            if actual != expected {
                return Err(TokenizerError::Encode(format!(
                    "ShareGPT batch encoding result count mismatch: expected {expected}, actual {actual}"
                ))
                .into());
            }
            self.encoded = encoded.into_iter();
        }
    }
}

/// ShareGPT JSON loader.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ShareGptDatasetLoader;
/// ShareGPT prompt/completion-pair composer.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ShareGptComposer;

/// The local path whose load takes the typed `sharegpt` decode, or `None` when
/// this source keeps the generic row reader.
///
/// Single owner of the gate, shared with the production-path reachability
/// guard (`crate::dataset::public_formats::production_path_tests`) so a source that can never satisfy it
/// is a test failure rather than a silent no-op.
pub(crate) fn sharegpt_typed_jsonl_path(source: &DatasetSource) -> Option<&std::path::Path> {
    match source {
        DatasetSource::Path(path) if uses_jsonl_framing(path) => Some(path),
        _ => None,
    }
}

/// Whether this configuration takes the typed `sharegpt` decode at all.
///
/// Only a source the shared reader decodes **per row** takes it. A
/// whole-document JSON body (a local `.json` file or a `.json` URL) is decoded
/// by the shared reader's whole-body `Value` gate before any per-row decode, so
/// the typed decoder would be *additional* work there: measured **+24.4%
/// `load()`** on a 2,000-row whole-document corpus, with identical composed
/// output. The shipped `sharegpt` key is exactly that route, so it keeps the
/// generic reader. A line-delimited body (`.jsonl`/`.ndjson`) is decoded per
/// line and the typed decoder replaces the per-line `Value` tree; a served
/// `HuggingFace` `/rows` page is decoded per row and the typed decoder replaces
/// the per-row `Value` parse.
///
/// Single owner of the fast-path gate: [`ShareGptDatasetLoader`] branches on
/// it, and the production-path reachability guard
/// (`crate::dataset::public_formats::production_path_tests`) asks the same question of every
/// `--public-dataset` key.
pub(crate) fn sharegpt_takes_typed_decode(config: &LoadConfig) -> bool {
    match &config.source {
        DatasetSource::Path(path) => uses_jsonl_framing(path),
        DatasetSource::Url(url) => url_is_line_delimited(url),
        _ => source_yields_authored_rows(&config.source),
    }
}

/// Whether a URL body is line-delimited, so the shared reader decodes each
/// line instead of building a whole-document `Value` tree first.
///
/// Matches the gate the `spec_bench` URL arm uses: only an explicit
/// `.jsonl`/`.ndjson` extension opts in. A query string or fragment is not
/// part of the extension.
fn url_is_line_delimited(url: &str) -> bool {
    let path = url.split(['?', '#']).next().unwrap_or(url);
    let extension = path
        .rsplit_once('.')
        .map(|(_, extension)| extension.to_ascii_lowercase());
    matches!(extension.as_deref(), Some("jsonl" | "ndjson"))
}

#[async_trait]
impl DatasetLoader for ShareGptDatasetLoader {
    fn name(&self) -> &str {
        "sharegpt"
    }
    fn can_load(&self, probe: &DatasetProbe) -> bool {
        probe
            .value
            .as_ref()
            .is_some_and(|value| value.get("conversations").is_some_and(Value::is_array))
    }
    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        // The composer reads one column, and the framework's generic row
        // reader decodes every row into a full `serde_json::Value` tree before
        // the composer reads that column out of it. Decode only the column
        // instead, on the sources that are decoded per row. The shipped
        // `sharegpt` key is a whole-document `.json` URL, whose whole-body
        // `Value` decode is the acceptance authority, so the typed decoder is
        // additional work there and that route keeps the generic reader; see
        // [`sharegpt_takes_typed_decode`].
        // This loader returns the source's rows in order without dropping any,
        // so `row_cap_bounds_source_read` is true and the registry leaves
        // `max_rows` on the config it hands here. The capped entry points carry
        // that cap into the reader: a whole-document `.json` URL (the shipped
        // `sharegpt` key) fetches only the byte prefix the cap needs instead of
        // downloading the whole corpus for the registry to truncate afterwards.
        with_public_download_context(config, "ShareGPT", async {
            match sharegpt_typed_jsonl_path(&config.source) {
                Some(path) => load_sharegpt_jsonl(path, config.max_rows),
                None if sharegpt_takes_typed_decode(config) => {
                    load_public_rows_capped_typed(config, sharegpt_decoder()).await
                }
                None => load_public_rows_capped(config).await,
            }
        })
        .await
    }
    // `load_public_rows` reads a local Parquet file through
    // `jsonl_or_json_rows`, so this format accepts one even though it is not a
    // Parquet-native loader. It takes a single file, never a shard directory.
    fn reads_parquet(&self) -> bool {
        true
    }
    fn reads_parquet_directories(&self) -> bool {
        false
    }
    fn row_cap_bounds_source_read(&self) -> bool {
        true
    }
    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "ShareGptDatasetLoader",
        },
        id: "sharegpt",
        registration_order: 6,
        register: |registry| registry.register_declared(
            "sharegpt",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(ShareGptDatasetLoader),
                ::std::sync::Arc::new(ShareGptComposer)
            )
        ),
    }
);

impl Composer for ShareGptComposer {
    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        self.compose_inner(rows, config, tokenizer, segments, session_ids, None)
    }

    fn compose_timed(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        _programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<Vec<Conversation>> {
        self.compose_inner(rows, config, tokenizer, segments, session_ids, timing)
    }
}

impl ShareGptComposer {
    /// Compose one corpus, optionally reporting the stage split.
    ///
    /// The stages are the row extraction that borrows each pair out of the
    /// decoded row, the corpus batch encode, the checked reconstruction that
    /// applies the token budget, and the serial intern/finalize pass. Each runs
    /// once per corpus, so a plain span is the right instrument here.
    fn compose_inner(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        session_ids: &mut SessionIdGenerator,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<Vec<Conversation>> {
        let budget = TokenBudget::from_config(config)?;
        let skip_min_output = config.output_length_distribution.is_some();
        // Python's ShareGPT loader selects models from its own RNG stream
        // (`sharegpt.py:71`, `:215-220`), not the shared composers'
        // `composer.turn.model_selection`.
        let mut finalizer = config.finalizer_with_model_stream(DATASET_LOADER_SHAREGPT)?;
        let mut conversations = Vec::with_capacity(rows.len());

        let extracted_rows: ExtractedShareGptRows<'_> = {
            let _span = timing.map(|timing| timing.span("sharegpt_extract"));
            rows.iter()
                .map(|row| {
                    let pairs = match &row.typed {
                        // The loader already decoded the one column this composer
                        // reads; there is no `Value` tree to borrow from.
                        Some(TypedRowPayload::Sharegpt(typed)) => {
                            sharegpt_pairs_owned(&typed.messages)
                        }
                        // Every other producer (Parquet, whole-document JSON,
                        // remote and Hugging Face sources) still hands over the
                        // decoded row.
                        _ => {
                            let messages = row.value.get("conversations")?.as_array()?;
                            sharegpt_pairs(messages)
                        }
                    };
                    (!pairs.is_empty()).then_some(pairs)
                })
                .collect()
        };

        // Encode and consume one tokenizer batch at a time, retaining only the
        // token lengths. Building a whole-corpus `Vec<Vec<u32>>` first keeps
        // every prompt and completion vector resident until interning begins;
        // the stream instead lets each batch's vectors drop as soon as its
        // lengths are taken, so peak token-vector residency is one tokenizer
        // batch.
        let mut token_lengths: Vec<Option<Vec<(usize, usize)>>> =
            Vec::with_capacity(extracted_rows.len());
        {
            let _span = timing.map(|timing| timing.span("sharegpt_encode"));
            // State the corpus total once so a cold build can publish the
            // tokenizer's linear-time encoder before the batch runs. The
            // process loads a dataset once, so without this every text of the
            // only build pays the unprepared encoder. The width is the pool
            // `encode_batch` fans out over, which is what makes the
            // publication decision repay on a wide host.
            let total_bytes: usize = extracted_rows
                .iter()
                .flatten()
                .flat_map(|pairs| pairs.iter())
                .map(|(prompt, completion)| prompt.len() + completion.len())
                .sum();
            // The preparation seam reports the batch decision that applies
            // *after* it prepared, so the composer takes that answer once and
            // hands it to the stream. Re-asking the tokenizer later would give
            // the decision two owners and could return a different answer than
            // the preparation just produced.
            let batch_encode = match sharegpt_publish_mode() {
                0 => tokenizer.prefers_batch_encode_for(total_bytes),
                2 => {
                    tokenizer.prepare_encode_path(total_bytes);
                    tokenizer.prefers_batch_encode_for(total_bytes)
                }
                _ => tokenizer.prepare_batch_for(total_bytes, tokenizer.count_batch_parallelism()),
            };
            let mut tokens = ShareGptTokenStream::new(&extracted_rows, tokenizer, batch_encode);
            for pairs in &extracted_rows {
                let Some(pairs) = pairs else {
                    token_lengths.push(None);
                    continue;
                };
                let mut lengths = Vec::with_capacity(pairs.len());
                for _ in pairs {
                    let prompt_tokens = tokens.next_tokens()?.ok_or_else(|| {
                        DatasetError::Tokenizer(
                            "ShareGPT batch encoding ended during checked reconstruction".into(),
                        )
                    })?;
                    let completion_tokens = tokens.next_tokens()?.ok_or_else(|| {
                        DatasetError::Tokenizer(
                            "ShareGPT batch encoding ended during checked reconstruction".into(),
                        )
                    })?;
                    lengths.push((prompt_tokens.len(), completion_tokens.len()));
                }
                token_lengths.push(Some(lengths));
            }
        }

        let prepared_rows: PreparedShareGptRows<'_> = {
            let _span = timing.map(|timing| timing.span("sharegpt_reconstruct"));
            let mut prepared_rows = Vec::with_capacity(extracted_rows.len());
            for (pairs, lengths) in extracted_rows.iter().zip(token_lengths) {
                let Some(pairs) = pairs.as_ref() else {
                    prepared_rows.push(None);
                    continue;
                };
                let Some(lengths) = lengths else {
                    prepared_rows.push(None);
                    continue;
                };
                let mut prepared = SmallVec::with_capacity(pairs.len());
                let mut is_valid = true;
                for ((prompt, _completion), (prompt_len, completion_len)) in
                    pairs.iter().zip(lengths)
                {
                    if !is_valid {
                        continue;
                    }
                    if !budget.pair_ok(prompt_len, completion_len, skip_min_output) {
                        is_valid = false;
                        continue;
                    }
                    let prompt_tokens = u32::try_from(prompt_len).map_err(|_| {
                        DatasetError::Validation(
                            "ShareGPT prompt length exceeds the u32 request limit".into(),
                        )
                    })?;
                    let completion_tokens = u32::try_from(completion_len).map_err(|_| {
                        DatasetError::Validation(
                            "ShareGPT completion length exceeds the u32 request limit".into(),
                        )
                    })?;
                    // Borrow the extracted row's text rather than cloning its
                    // `Cow`: ShareGPT keeps the authored `value` verbatim, so
                    // the extracted text is always `Cow::Borrowed` and a clone
                    // would only keep a second copy resident through interning.
                    // `extracted_rows` outlives `prepared_rows`, so the borrow
                    // is valid.
                    prepared.push((
                        Cow::Borrowed(prompt.as_ref()),
                        prompt_tokens,
                        completion_tokens,
                    ));
                }
                prepared_rows.push(is_valid.then_some(prepared));
            }
            prepared_rows
        };

        let skipped = prepared_rows.iter().filter(|row| row.is_none()).count();
        {
            let _span = timing.map(|timing| timing.span("sharegpt_intern"));
            for prepared in prepared_rows.into_iter().flatten() {
                let mut conversation = Conversation::new(session_ids.next_id());

                for (prompt, prompt_tokens, output_tokens) in prepared {
                    let input_tokens = Some(u64::from(prompt_tokens));
                    // `prompt` is a `Cow<str>` and therefore already valid UTF-8;
                    // the byte-taking entry point would re-validate the whole
                    // prompt before storing it.
                    let handle = segments.intern_text_str("user", &prompt, prompt_tokens)?;

                    let mut turn = Turn {
                        max_tokens: Some(output_tokens.max(1)),
                        input_tokens,
                        content: smallvec![ContentGroup {
                            kind: MediaKind::Text,
                            name: "".into(),
                            handles: smallvec![handle],
                            uuids: smallvec![],
                            intentional_empty: false,
                        }],
                        ..Turn::default()
                    };
                    finalizer.finalize_turn(&mut turn)?;
                    conversation.turns.push(turn);
                }
                conversations.push(conversation);
            }
        }
        // Unconditional accounting, matching the oracle's debug summary
        // (`sharegpt.py:171-174`): it fires even when the token budget rejected
        // every row and no `max_conversations` was requested. It is `debug!`,
        // so a zero-survivor load is silent at the default `info` level —
        // `warn_on_short_conversation_cap` below is the only always-on signal,
        // and it speaks only when an integer cap was requested and missed.
        tracing::debug!(
            produced = conversations.len(),
            total = rows.len(),
            skipped,
            "composed ShareGPT dataset; rows with no usable pair or a pair the token budget \
             rejected were skipped"
        );
        warn_on_short_conversation_cap(config, rows.len(), conversations.len(), skipped);
        Ok(conversations)
    }
}

/// Read one local JSONL corpus, keeping only each row's `conversations` column.
///
/// Framing, blank-line handling, and the per-row error text all match
/// [`crate::dataset::loader::rows_from_owned_bytes`]; the difference is that a
/// row is decoded directly into [`SharegptRow`] instead of into a
/// `serde_json::Value` tree that composition would read one column out of and
/// then drop.
///
/// The authored bytes are not retained. This composer reads only the typed
/// column, so a per-row `wire` slice would keep the whole source buffer
/// resident for the entire load and compose for nothing.
///
/// `max_rows` stops the per-row decode at the cap. This loader returns the
/// source's rows in order without dropping any, so the retained rows are the
/// same prefix the uncapped decode produces and the registry would truncate to
/// afterwards. The file bytes are still read whole; only the decode is bounded.
fn load_sharegpt_jsonl(path: &Path, max_rows: Option<usize>) -> Result<Vec<RawRow>> {
    let bytes = read_plain_file(path)?;
    let mut rows = Vec::new();
    // One shared path for the whole file: a per-row `Arc::from` would allocate
    // a fresh `Arc` for every row.
    let shared_path: std::sync::Arc<Path> = std::sync::Arc::from(path);
    for (line_index, line) in universal_jsonl_lines(&bytes).enumerate() {
        if max_rows.is_some_and(|cap| rows.len() >= cap) {
            break;
        }
        let (text, line) = match trim_jsonl_line_utf8(line) {
            Ok(text) => (Some(text), text.as_bytes()),
            Err(line) => (None, line),
        };
        if line.is_empty() {
            continue;
        }
        let origin = RowOrigin::FileLine {
            path: std::sync::Arc::clone(&shared_path),
            line: line_index + 1,
        };
        let messages = match text {
            Some(text) => decode_sharegpt_row_str(text),
            None => decode_sharegpt_row(line),
        }
        .map_err(|error| DatasetError::Validation(format!("{origin}: invalid JSON: {error}")))?;
        rows.push(RawRow {
            source_scope: None,
            value: Value::Null,
            wire: None,
            session_id: None,
            group_key: None,
            typed: Some(TypedRowPayload::Sharegpt(Box::new(SharegptRow {
                messages,
            }))),
            origin,
        });
    }
    Ok(rows)
}

/// Decode one authored row into the `conversations` column the composer reads.
///
/// This accepts exactly what `serde_json::from_slice::<Value>` followed by
/// `value.get("conversations").and_then(Value::as_array)` accepted — duplicate
/// members last-wins, a non-object row carrying no column, non-object entries
/// dropped, and the same number-range and recursion limits on every member —
/// while materializing only the roles and text the pairing rules compare.
fn decode_sharegpt_row(line: &[u8]) -> serde_json::Result<Vec<SharegptMessage>> {
    serde_json::from_slice::<ConversationsColumn>(line).map(|column| column.messages)
}

/// Decode one authored row whose bytes are already known to be UTF-8.
///
/// `serde_json::from_slice` drives `SliceRead`, which re-validates UTF-8 for
/// every string in the row; `from_str` drives `StrRead`, which runs the same
/// escape scan, control-character rejection and `\u` checks but trusts the
/// `&str` guarantee instead of rescanning. The line was validated once by
/// [`trim_jsonl_line_utf8`], so the per-string pass is pure duplication.
fn decode_sharegpt_row_str(text: &str) -> serde_json::Result<Vec<SharegptMessage>> {
    serde_json::from_str::<ConversationsColumn>(text).map(|column| column.messages)
}

/// The per-row typed decoder a source-agnostic reader applies for sharegpt.
///
/// A line the column decode rejects — invalid JSON — returns `None`, so the
/// reader keeps the generic `Value` row and reports the diagnostic it always
/// did for that line.
///
/// The reader hands over already-trimmed authored bytes, so the UTF-8 fast
/// path [`decode_sharegpt_row_str`] applies whenever the line is valid UTF-8;
/// a line that is not falls back to the slice reader, which reports the same
/// error the generic path would.
fn sharegpt_decoder() -> TypedRowDecoder {
    std::sync::Arc::new(|_row_index: usize, line: &[u8]| {
        let messages = match std::str::from_utf8(line) {
            Ok(text) => decode_sharegpt_row_str(text),
            Err(_) => decode_sharegpt_row(line),
        };
        messages
            .ok()
            .map(|messages| TypedRowPayload::Sharegpt(Box::new(SharegptRow { messages })))
    })
}

/// A row's `conversations` member; absent, or not an array, means no messages.
struct ConversationsColumn {
    messages: Vec<SharegptMessage>,
}

impl<'de> serde::Deserialize<'de> for ConversationsColumn {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ColumnVisitor;
        impl<'de> Visitor<'de> for ColumnVisitor {
            type Value = ConversationsColumn;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a ShareGPT row object")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut members: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut messages = Vec::new();
                while let Some(name) = members.next_key::<MemberName<'de>>()? {
                    if name.as_str() == "conversations" {
                        messages = members.next_value::<Conversations>()?.messages;
                    } else {
                        members.next_value::<ValidatedIgnored>()?;
                    }
                }
                Ok(ConversationsColumn { messages })
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut values: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                drain_seq(&mut values)?;
                Ok(ConversationsColumn {
                    messages: Vec::new(),
                })
            }
            fn visit_bool<E: serde::de::Error>(
                self,
                _: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(ConversationsColumn::empty())
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(ConversationsColumn::empty())
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(ConversationsColumn::empty())
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(ConversationsColumn::empty())
            }
            fn visit_str<E: serde::de::Error>(
                self,
                _: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(ConversationsColumn::empty())
            }
            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(ConversationsColumn::empty())
            }
        }
        deserializer.deserialize_any(ColumnVisitor)
    }
}

impl ConversationsColumn {
    fn empty() -> Self {
        Self {
            messages: Vec::new(),
        }
    }
}

impl Conversations {
    fn empty() -> Self {
        Self {
            messages: Vec::new(),
        }
    }
}

/// The message objects of a `conversations` array.
struct Conversations {
    messages: Vec<SharegptMessage>,
}

impl<'de> serde::Deserialize<'de> for Conversations {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ConversationsVisitor;
        impl<'de> Visitor<'de> for ConversationsVisitor {
            type Value = Conversations;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a ShareGPT conversations array")
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut entries: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut messages = Vec::new();
                while let Some(entry) = entries.next_element::<MessageEntry>()? {
                    if let Some(message) = entry.0 {
                        messages.push(message);
                    }
                }
                Ok(Conversations { messages })
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut members: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                drain_map(&mut members)?;
                Ok(Conversations::empty())
            }
            fn visit_bool<E: serde::de::Error>(
                self,
                _: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(Conversations::empty())
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(Conversations::empty())
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(Conversations::empty())
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(Conversations::empty())
            }
            fn visit_str<E: serde::de::Error>(
                self,
                _: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(Conversations::empty())
            }
            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(Conversations::empty())
            }
        }
        deserializer.deserialize_any(ConversationsVisitor)
    }
}

/// One conversation entry: a message object, or nothing.
///
/// A non-object entry is not a message, matching the borrowed path's
/// `filter_map(Value::as_object)`.
struct MessageEntry(Option<SharegptMessage>);

impl<'de> serde::Deserialize<'de> for MessageEntry {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct EntryVisitor;
        impl<'de> Visitor<'de> for EntryVisitor {
            type Value = MessageEntry;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a ShareGPT message object")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut members: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut role = SharegptRole::Other;
                let mut content = None;
                while let Some(name) = members.next_key::<MemberName<'de>>()? {
                    match name.as_str() {
                        "from" => role = members.next_value::<RoleMember>()?.0,
                        "value" => content = members.next_value::<TextMember>()?.0,
                        _ => {
                            members.next_value::<ValidatedIgnored>()?;
                        }
                    }
                }
                Ok(MessageEntry(Some(SharegptMessage { role, content })))
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut values: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                drain_seq(&mut values)?;
                Ok(MessageEntry(None))
            }
            fn visit_bool<E: serde::de::Error>(
                self,
                _: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(MessageEntry(None))
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(MessageEntry(None))
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(MessageEntry(None))
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(MessageEntry(None))
            }
            fn visit_str<E: serde::de::Error>(
                self,
                _: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(MessageEntry(None))
            }
            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(MessageEntry(None))
            }
        }
        deserializer.deserialize_any(EntryVisitor)
    }
}

/// A message's `from` role.
struct RoleMember(SharegptRole);

/// A message's `value` text.
struct TextMember(Option<String>);

/// A member value that accepts any JSON shape: a string is kept according to
/// the member's own rule and everything else is discarded after validation.
trait JsonMemberValue: Sized {
    fn from_text(text: Cow<'_, str>) -> Self;
    fn from_other() -> Self;
}

impl JsonMemberValue for RoleMember {
    fn from_text(text: Cow<'_, str>) -> Self {
        Self(role_of(&text))
    }
    fn from_other() -> Self {
        Self(SharegptRole::Other)
    }
}

impl JsonMemberValue for TextMember {
    fn from_text(text: Cow<'_, str>) -> Self {
        Self(Some(text.into_owned()))
    }
    fn from_other() -> Self {
        Self(None)
    }
}

/// Declare a member whose value may be any JSON shape.
macro_rules! any_json_member {
    ($member:ident) => {
        impl<'de> serde::Deserialize<'de> for $member {
            fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                struct MemberVisitor;
                impl<'de> Visitor<'de> for MemberVisitor {
                    type Value = $member;
                    fn expecting(
                        &self,
                        formatter: &mut std::fmt::Formatter<'_>,
                    ) -> std::fmt::Result {
                        formatter.write_str("any JSON value")
                    }
                    fn visit_bool<E: serde::de::Error>(
                        self,
                        _: bool,
                    ) -> std::result::Result<Self::Value, E> {
                        Ok($member::from_other())
                    }
                    fn visit_i64<E: serde::de::Error>(
                        self,
                        _: i64,
                    ) -> std::result::Result<Self::Value, E> {
                        Ok($member::from_other())
                    }
                    fn visit_u64<E: serde::de::Error>(
                        self,
                        _: u64,
                    ) -> std::result::Result<Self::Value, E> {
                        Ok($member::from_other())
                    }
                    fn visit_f64<E: serde::de::Error>(
                        self,
                        _: f64,
                    ) -> std::result::Result<Self::Value, E> {
                        Ok($member::from_other())
                    }
                    fn visit_unit<E: serde::de::Error>(
                        self,
                    ) -> std::result::Result<Self::Value, E> {
                        Ok($member::from_other())
                    }
                    fn visit_str<E: serde::de::Error>(
                        self,
                        text: &str,
                    ) -> std::result::Result<Self::Value, E> {
                        Ok($member::from_text(Cow::Borrowed(text)))
                    }
                    fn visit_borrowed_str<E: serde::de::Error>(
                        self,
                        text: &'de str,
                    ) -> std::result::Result<Self::Value, E> {
                        Ok($member::from_text(Cow::Borrowed(text)))
                    }
                    fn visit_string<E: serde::de::Error>(
                        self,
                        text: String,
                    ) -> std::result::Result<Self::Value, E> {
                        Ok($member::from_text(Cow::Owned(text)))
                    }
                    fn visit_seq<A: SeqAccess<'de>>(
                        self,
                        mut values: A,
                    ) -> std::result::Result<Self::Value, A::Error> {
                        drain_seq(&mut values)?;
                        Ok($member::from_other())
                    }
                    fn visit_map<A: MapAccess<'de>>(
                        self,
                        mut members: A,
                    ) -> std::result::Result<Self::Value, A::Error> {
                        drain_map(&mut members)?;
                        Ok($member::from_other())
                    }
                }
                deserializer.deserialize_any(MemberVisitor)
            }
        }
    };
}

any_json_member!(RoleMember);
any_json_member!(TextMember);

/// The pairing rules compare only these two roles, so no other role text is
/// retained.
fn role_of(role: &str) -> SharegptRole {
    match role {
        "human" => SharegptRole::Human,
        "gpt" => SharegptRole::Gpt,
        _ => SharegptRole::Other,
    }
}

/// A JSON member name, borrowed from the input when it needs no unescaping.
///
/// A `String` per member name is exactly the allocation this path exists to
/// avoid, while `&str` alone would reject an escaped name that a `Value` decode
/// accepts.
enum MemberName<'de> {
    Borrowed(&'de str),
    Owned(String),
}

impl MemberName<'_> {
    fn as_str(&self) -> &str {
        match self {
            Self::Borrowed(name) => name,
            Self::Owned(name) => name,
        }
    }
}

impl<'de> serde::Deserialize<'de> for MemberName<'de> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct NameVisitor;
        impl<'de> Visitor<'de> for NameVisitor {
            type Value = MemberName<'de>;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON member name")
            }
            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                name: &'de str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(MemberName::Borrowed(name))
            }
            fn visit_str<E: serde::de::Error>(
                self,
                name: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(MemberName::Owned(name.to_owned()))
            }
            fn visit_string<E: serde::de::Error>(
                self,
                name: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(MemberName::Owned(name))
            }
        }
        deserializer.deserialize_any(NameVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn pairs_preserve_values_and_inline_capacity() {
        for count in 0..=5 {
            let messages = (0..count)
                .flat_map(|index| {
                    [
                        json!({"from": "human", "value": format!("prompt {index}")}),
                        json!({"from": "gpt", "value": format!("completion {index}")}),
                    ]
                })
                .collect::<Vec<_>>();
            let pairs = sharegpt_pairs(&messages);
            let expected = (0..count)
                .map(|index| (format!("prompt {index}"), format!("completion {index}")))
                .collect::<Vec<_>>();
            assert_eq!(pairs.len(), expected.len());
            for ((prompt, completion), (expected_prompt, expected_completion)) in
                pairs.iter().zip(&expected)
            {
                assert_eq!(prompt, expected_prompt);
                assert_eq!(completion, expected_completion);
                assert!(matches!(prompt, Cow::Borrowed(_)));
                assert!(matches!(completion, Cow::Borrowed(_)));
            }
            assert_eq!(pairs.spilled(), count > 2);
        }
    }

    /// Authored rows exercising every shape the pairing rules branch on.
    const PAIRING_ROWS: &[&str] = &[
        r#"{"conversations":[{"from":"human","value":" a "},{"from":"gpt","value":"b"}]}"#,
        r#"{"conversations":[{"value":" raw "},{"value":" answer "}]}"#,
        r#"{"conversations":[{"from":"system","value":"s"},{"from":"human","value":"<image> p"},{"from":"gpt","value":" c "},{"from":"human","value":""},{"from":"gpt","value":"x"}]}"#,
        r#"{"conversations":[]}"#,
        r#"{"conversations":"not-an-array"}"#,
        r#"{"conversations":null}"#,
        r#"{"id":"no-conversations"}"#,
        r#"[1,2,3]"#,
        r#""scalar""#,
        r#"{"conversations":[1,{"from":"human","value":"q"},{"from":"gpt","value":"r"}]}"#,
        r#"{"conversations":[{"from":7,"value":"q"},{"from":"gpt","value":"r"}]}"#,
        r#"{"conversations":[{"from":"human","value":5},{"from":"human","value":"q"},{"from":"gpt","value":"r"}]}"#,
    ];

    #[test]
    fn typed_rows_pair_exactly_like_the_borrowed_value_rows() {
        for row in PAIRING_ROWS {
            let value: Value = serde_json::from_str(row).expect("fixture row is JSON");
            let borrowed_messages = value
                .get("conversations")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let borrowed = sharegpt_pairs(borrowed_messages);
            let messages = decode_sharegpt_row(row.as_bytes()).expect("typed row decodes");
            let typed = sharegpt_pairs_owned(&messages);
            assert_eq!(typed.as_slice(), borrowed.as_slice(), "{row}");
        }
    }

    /// A non-`human`/`gpt` message between a prompt and its reply must not
    /// break the pair.
    ///
    /// The oracle filters to the two participating roles before walking
    /// adjacency — `role_msgs = [c for c in message_dicts if c.get("from") in
    /// ("human", "gpt")]` (`sharegpt.py:198`) — so `[human, system, gpt]` is
    /// one pair, not zero.
    #[test]
    fn a_non_participating_message_between_a_pair_does_not_break_it() {
        let cases: &[(&str, usize)] = &[
            (
                r#"{"conversations":[{"from":"human","value":"q"},{"from":"system","value":"s"},{"from":"gpt","value":"a"}]}"#,
                1,
            ),
            (
                r#"{"conversations":[{"from":"human","value":"q"},{"from":"tool","value":"r"},{"from":"gpt","value":"a"}]}"#,
                1,
            ),
            (
                r#"{"conversations":[{"from":"human","value":"q1"},{"from":"system","value":"s"},{"from":"gpt","value":"a1"},{"from":"human","value":"q2"},{"from":"gpt","value":"a2"}]}"#,
                2,
            ),
        ];
        for (row, expected) in cases {
            let value: Value = serde_json::from_str(row).expect("fixture row is JSON");
            let borrowed = sharegpt_pairs(value["conversations"].as_array().expect("array"));
            let messages = decode_sharegpt_row(row.as_bytes()).expect("typed row decodes");
            let typed = sharegpt_pairs_owned(&messages);
            assert_eq!(borrowed.len(), *expected, "{row}");
            assert_eq!(typed.as_slice(), borrowed.as_slice(), "{row}");
        }
    }

    #[test]
    fn from_roles_are_case_sensitive_on_both_decode_paths() {
        for (human, gpt, expected_pairs) in [
            ("Human", "gpt", 0),
            ("human", "GPT", 0),
            // Neither role participates: the oracle's first-two-values
            // fallback applies, without normalizing either value.
            ("Human", "GPT", 1),
        ] {
            let value = serde_json::json!({"conversations": [
                {"from": human, "value": " q "},
                {"from": gpt, "value": " a "}
            ]});
            let row = serde_json::to_vec(&value).expect("JSON");
            let borrowed = sharegpt_pairs(value["conversations"].as_array().expect("array"));
            let messages = decode_sharegpt_row(&row).expect("typed row decodes");
            let typed = sharegpt_pairs_owned(&messages);
            assert_eq!(borrowed.len(), expected_pairs, "{human}/{gpt}");
            assert_eq!(typed.as_slice(), borrowed.as_slice(), "{human}/{gpt}");
            if expected_pairs == 1 {
                assert_eq!(borrowed[0], (Cow::Borrowed(" q "), Cow::Borrowed(" a ")));
            }
        }
    }

    #[test]
    fn duplicate_members_keep_the_last_value_like_a_value_decode() {
        let row = br#"{"conversations":[{"from":"gpt","value":"ignored"},{"from":"human","value":"first"},{"from":"gpt","value":"second"}],"conversations":[{"from":"human","value":"prompt"},{"from":"gpt","value":"completion"}]}"#;
        let messages = decode_sharegpt_row(row).expect("typed row decodes");
        let typed = sharegpt_pairs_owned(&messages);
        let value: Value = serde_json::from_slice(row).expect("fixture row is JSON");
        let borrowed = sharegpt_pairs(value["conversations"].as_array().expect("array"));
        assert_eq!(
            typed.as_slice(),
            &[(Cow::Borrowed("prompt"), Cow::Borrowed("completion"))]
        );
        assert_eq!(typed.as_slice(), borrowed.as_slice());
    }

    #[test]
    fn ignored_members_keep_the_value_decoders_number_range_check() {
        // `serde::de::IgnoredAny` would skip this without the range check the
        // whole-row `Value` decode applies; the typed path must still refuse it.
        let row = br#"{"id":1e400,"conversations":[{"from":"human","value":"p"},{"from":"gpt","value":"c"}]}"#;
        assert!(serde_json::from_slice::<Value>(row).is_err());
        assert!(decode_sharegpt_row(row).is_err());
    }

    fn fixture(rows: usize) -> (tempfile::TempDir, DatasetSource) {
        let directory = tempfile::tempdir().expect("temporary fixture directory");
        let path = directory.path().join("sharegpt.jsonl");
        let mut corpus = String::new();
        for index in 0..rows {
            corpus.push_str(
                &json!({
                    "id": format!("row-{index}"),
                    "conversations": [
                        {"from": "human", "value": format!("prompt {index} {}", "x".repeat(64))},
                        {"from": "gpt", "value": format!("completion {index} {}", "y".repeat(64))},
                        {"from": "human", "value": format!("follow-up {index} {}", "z".repeat(64))},
                        {"from": "gpt", "value": format!("answer {index} {}", "w".repeat(64))},
                    ],
                })
                .to_string(),
            );
            corpus.push('\n');
        }
        std::fs::write(&path, corpus).expect("write fixture");
        (directory, DatasetSource::Path(path))
    }

    /// One call the composer made to the tokenizer's batch seams, in order.
    #[derive(Clone, Debug)]
    enum SeamEvent {
        /// `prepare_batch_for(total_bytes, parallelism)`.
        Prepare(usize, usize),
        /// `encode_batch` over `bytes` of text.
        EncodeBatch(usize),
    }

    /// A tiktoken tokenizer that records the batch seams the composer uses.
    ///
    /// It delegates every call to the real tokenizer, so the ids and counts are
    /// the production ones, and records the interleaved call order so a prepare
    /// moved after the first chunk changes the log.
    struct SeamRecordingTokenizer {
        inner: aiperf_core::tokenizers::TiktokenTokenizer,
        events: std::sync::Mutex<Vec<SeamEvent>>,
    }

    impl SeamRecordingTokenizer {
        fn new() -> Self {
            Self {
                inner: aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
                events: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn events(&self) -> Vec<SeamEvent> {
            self.events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
        }

        fn record(&self, event: SeamEvent) {
            self.events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(event);
        }
    }

    impl TextTokenizer for SeamRecordingTokenizer {
        fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
            self.inner.encode(text)
        }

        fn encode_batch(
            &self,
            texts: &[&str],
        ) -> aiperf_core::model::exchange::TokenizerResult<Vec<Vec<u32>>> {
            self.record(SeamEvent::EncodeBatch(
                texts.iter().map(|text| text.len()).sum(),
            ));
            self.inner.encode_batch(texts)
        }

        fn count_batch_parallelism(&self) -> usize {
            self.inner.count_batch_parallelism()
        }

        fn prepare_batch_for(&self, total_bytes: usize, parallelism: usize) -> bool {
            self.record(SeamEvent::Prepare(total_bytes, parallelism));
            self.inner.prepare_batch_for(total_bytes, parallelism)
        }

        fn decode(
            &self,
            token_ids: &[u32],
        ) -> aiperf_core::model::exchange::TokenizerResult<String> {
            self.inner.decode(token_ids)
        }

        fn bos_token_id(&self) -> Option<u32> {
            self.inner.bos_token_id()
        }

        fn eos_token_id(&self) -> Option<u32> {
            self.inner.eos_token_id()
        }

        fn name(&self) -> &str {
            "seam-recording"
        }
    }

    /// The composer must state its whole corpus total to the batch preparation
    /// seam before the first chunk.
    ///
    /// The regression this guards: dropping the statement leaves every id and
    /// count identical but runs the whole corpus on the unprepared encoder on a
    /// cold build, because `encode_batch` never publishes the rank table itself.
    /// The seam is self-gating — it publishes only above the width-scaled
    /// break-even — so this asserts the call, its exact total and its width
    /// rather than a seam publication, which would need a multi-megabyte corpus
    /// and a fresh process. The warm calls below publish the rank table from
    /// this fixture as setup; that is not the seam's publication, and it does
    /// not make one observable in this process.
    #[tokio::test]
    async fn compose_states_the_corpus_total_to_the_prepare_seam() {
        use std::sync::Arc;

        use crate::dataset::loaders::compose::ComposeConfig;
        use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
        use aiperf_core::rng::RngRoot;

        let (_directory, source) = fixture(3);
        let tokenizer = SeamRecordingTokenizer::new();
        // The batch decision is process-global: `prefers_batch_encode_for`
        // reads `WARM_CALLS` in the core tiktoken implementation, which the
        // sibling batch test in `benchmarks.rs` advances.
        // A 3-row fixture is far below the 512 KiB spawn break-even, so without
        // this the serial per-text loop runs and `encoded` is 0 — the test then
        // passes or fails depending on what ran before it in the same process.
        // Mark the tokenizer as a repeated build, as the sibling batch tests do,
        // so the assertion is about the composer rather than about test order.
        // One call satisfies the batch gate; the second also publishes the rank
        // table in the core tiktoken implementation, as a
        // repeated build would.
        tokenizer.inner.warm_encode_path();
        tokenizer.inner.warm_encode_path();
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(ShareGptDatasetLoader),
                Arc::new(ShareGptComposer),
            ))
            .expect("register sharegpt");
        registry
            .build_dataset(
                Some("sharegpt"),
                &LoadConfig::new(source),
                &ComposeConfig::new("model", RngRoot::new(Some(5))),
                &tokenizer,
            )
            .await
            .expect("sharegpt build");

        let events = tokenizer.events();
        let Some(SeamEvent::Prepare(total, width)) = events.first() else {
            panic!(
                "the composer must state the batch total before the first chunk, got {events:?}"
            );
        };
        assert_eq!(
            *width,
            tokenizer.count_batch_parallelism(),
            "the stated width must be the pool `encode_batch` fans out over"
        );
        let encoded: usize = events
            .iter()
            .filter_map(|event| match event {
                SeamEvent::EncodeBatch(bytes) => Some(bytes),
                SeamEvent::Prepare(..) => None,
            })
            .sum();
        assert!(encoded > 0, "the build must encode the authored corpus");
        assert_eq!(
            *total, encoded,
            "the stated total must equal the bytes the batch actually encodes"
        );
    }

    /// RANDOM model selection draws the loader's own RNG stream.
    ///
    /// The oracle derives `dataset.loader.sharegpt` in the loader
    /// (`sharegpt.py:71`) and consults it in `_select_model_name`
    /// (`sharegpt.py:215-220`); it never draws the shared composers'
    /// `composer.turn.model_selection`. The expected sequence is the CPython
    /// one: `random.Random(int.from_bytes(sha256(b"42:dataset.loader.sharegpt")
    /// .digest()[:8], "big")).choice(models)`. The shared stream would give
    /// `alpha, beta, gamma, gamma, alpha, gamma, alpha, beta` for the same seed
    /// and models, so this fails if the composer is not wired to the ShareGPT
    /// stream.
    #[tokio::test]
    async fn random_model_selection_draws_the_sharegpt_stream() {
        use std::sync::Arc;

        use crate::dataset::loaders::compose::{ComposeConfig, RandomModelSelectorFactory};
        use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
        use crate::dataset::model::ModelId;
        use aiperf_core::rng::RngRoot;
        use aiperf_core::tokenizers::TiktokenTokenizer;

        // Four rows, two pairs each: eight finalized turns.
        let (_directory, source) = fixture(4);
        let mut compose = ComposeConfig::new("alpha", RngRoot::new(Some(42)));
        compose.models = ["alpha", "beta", "gamma"]
            .into_iter()
            .map(ModelId::from)
            .collect();
        compose.model_selector = Arc::new(RandomModelSelectorFactory);

        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(ShareGptDatasetLoader),
                Arc::new(ShareGptComposer),
            ))
            .expect("register sharegpt");
        let dataset = registry
            .build_dataset(
                Some("sharegpt"),
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect("sharegpt build");

        let selected: Vec<&str> = dataset
            .conversations()
            .iter()
            .flat_map(|conversation| conversation.turns.iter())
            .map(|turn| {
                turn.model
                    .as_ref()
                    .expect("every finalized turn carries a model")
                    .as_str()
            })
            .collect();
        assert_eq!(
            selected,
            [
                "gamma", "alpha", "gamma", "beta", "gamma", "gamma", "gamma", "gamma"
            ]
        );
    }

    #[tokio::test]
    async fn jsonl_load_carries_a_typed_column_and_no_value_tree() {
        let (_directory, source) = fixture(4);
        let rows = ShareGptDatasetLoader
            .load(&LoadConfig::new(source))
            .await
            .expect("typed load");
        assert_eq!(rows.len(), 4);
        for row in &rows {
            assert!(
                row.value.is_null(),
                "a typed row must not also retain a Value tree"
            );
            let Some(TypedRowPayload::Sharegpt(typed)) = &row.typed else {
                panic!("every JSONL row carries a typed sharegpt column");
            };
            assert_eq!(typed.messages.len(), 4);
            // Only the two roles the pairing rules compare are retained.
            assert_eq!(typed.messages[0].role, SharegptRole::Human);
            assert_eq!(typed.messages[1].role, SharegptRole::Gpt);
        }
        assert!(
            rows.iter().all(|row| row.wire.is_none()),
            "the composer reads only the typed column, so the source buffer is released"
        );
    }

    /// The `&str` fast path must decode exactly what the byte decoder decoded,
    /// for every authored shape the pairing rules branch on.
    #[test]
    fn str_and_slice_decoders_agree_on_every_authored_shape() {
        for row in PAIRING_ROWS {
            let from_str = decode_sharegpt_row_str(row).expect("fixture decodes");
            let from_slice = decode_sharegpt_row(row.as_bytes()).expect("fixture decodes");
            assert_eq!(
                sharegpt_pairs_owned(&from_str).as_slice(),
                sharegpt_pairs_owned(&from_slice).as_slice(),
                "{row}"
            );
        }
    }

    /// A line that is not valid UTF-8 never reaches the `&str` entry point: it
    /// falls back to the byte decoder, so the rejection keeps that decoder's
    /// exact position and wording.
    #[test]
    fn invalid_utf8_row_keeps_the_byte_decoder_error() {
        let mut line = br#"{"conversations":[{"from":"human","value":""#.to_vec();
        line.extend_from_slice(&[0xff, 0xfe]);
        line.extend_from_slice(br#""}]}"#);
        let expected = serde_json::from_slice::<Value>(&line).expect_err("fixture is not UTF-8");
        let error = decode_sharegpt_row(&line).expect_err("invalid UTF-8 must be rejected");
        assert_eq!(error.to_string(), expected.to_string());
    }

    /// A raw control character inside a string is invalid JSON. `StrRead` still
    /// runs `skip_to_escape(true)`, so the fast path keeps the rejection.
    #[test]
    fn raw_control_character_in_a_string_is_still_rejected() {
        let directory = tempfile::tempdir().expect("temporary fixture directory");
        let path = directory.path().join("control.jsonl");
        let mut corpus = br#"{"conversations":[{"from":"human","value":"a"#.to_vec();
        corpus.push(0x01);
        corpus.extend_from_slice(br#"b"}]}"#);
        std::fs::write(&path, &corpus).expect("write fixture");
        let error =
            load_sharegpt_jsonl(&path, None).expect_err("a raw control character is invalid");
        assert!(
            format!("{error}").contains("control character"),
            "got {error}"
        );
    }

    /// A lone surrogate in a `\u` escape is invalid in a UTF-8 string and is
    /// rejected only because the escape scan keeps `validate = true`.
    #[test]
    fn lone_surrogate_escape_is_still_rejected() {
        let row = br#"{"conversations":[{"from":"human","value":"a\udc00b"}]}"#;
        let text = std::str::from_utf8(row).expect("fixture is ASCII");
        let error = decode_sharegpt_row_str(text).expect_err("a lone surrogate is invalid");
        assert!(
            error.to_string().to_lowercase().contains("surrogate"),
            "got {error}"
        );
    }

    /// `\u0000` is a legal JSON escape; the fast path must not start rejecting
    /// it, and the decoded text must be the authored content.
    #[test]
    fn escaped_nul_still_decodes() {
        let row = br#"{"conversations":[{"from":"human","value":"a\u0000b"},{"from":"gpt","value":"c"}]}"#;
        let text = std::str::from_utf8(row).expect("fixture is ASCII");
        let messages = decode_sharegpt_row_str(text).expect("an escaped NUL is legal JSON");
        assert_eq!(messages[0].content.as_deref(), Some("a\u{0}b"));
    }

    /// Valid multibyte text must decode to exactly the authored content.
    #[test]
    fn valid_multibyte_text_decodes_through_the_str_path() {
        let row = "{\"conversations\":[{\"from\":\"human\",\"value\":\"héllo — ✓\"},{\"from\":\"gpt\",\"value\":\"ok\"}]}";
        let messages = decode_sharegpt_row_str(row).expect("valid UTF-8 must decode");
        assert_eq!(
            sharegpt_pairs_owned(&messages).as_slice(),
            &[(Cow::Borrowed("héllo — ✓"), Cow::Borrowed("ok"))]
        );
    }

    /// The typed channel is reachable through a local `.jsonl` path, so a
    /// test that builds through the registry is the only thing that would catch
    /// the `TypedRowPayload::Sharegpt` arm being dropped. Without that arm the
    /// composer reads `Value::Null`, finds no conversations, and produces an
    /// empty dataset — with every decoder-level test still green.
    ///
    /// Python's `ShareGPTLoader._select_model_name` draws `RANDOM` model choices
    /// from `rng.derive("dataset.loader.sharegpt")`, not the composer stream.
    ///
    /// Expected values come from Python's own derivation
    /// (`common/random_generator.py`): `child_seed =
    /// int.from_bytes(sha256(b"42:dataset.loader.sharegpt")[:8], "big")`, then
    /// `random.Random(child_seed).choice(["alpha", "beta", "gamma"])` once per
    /// turn. The composer stream would give alpha, beta, gamma, gamma, ...
    #[tokio::test]
    async fn random_model_selection_follows_the_python_sharegpt_stream() {
        use std::sync::Arc;

        use crate::dataset::loaders::compose::{ComposeConfig, RandomModelSelectorFactory};
        use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
        use aiperf_core::rng::RngRoot;
        use aiperf_core::tokenizers::TiktokenTokenizer;

        let (_directory, source) = fixture(4);
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(ShareGptDatasetLoader),
                Arc::new(ShareGptComposer),
            ))
            .expect("register sharegpt");
        let mut compose = ComposeConfig::new("alpha", RngRoot::new(Some(42)));
        compose.models = ["alpha", "beta", "gamma"].map(Into::into).to_vec();
        compose.model_selector = Arc::new(RandomModelSelectorFactory);
        let dataset = registry
            .build_dataset(
                Some("sharegpt"),
                &LoadConfig::new(source),
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect("sharegpt build");

        let models: Vec<String> = dataset
            .conversations()
            .iter()
            .flat_map(|conversation| conversation.turns.iter())
            .map(|turn| turn.model.as_ref().expect("model selected").to_string())
            .collect();
        assert_eq!(
            models,
            [
                "gamma", "alpha", "gamma", "beta", "gamma", "gamma", "gamma", "gamma"
            ],
            "one RANDOM draw per turn from the dataset.loader.sharegpt stream"
        );
    }

    #[tokio::test]
    async fn a_local_jsonl_build_composes_the_same_conversations_as_inline_rows() {
        use std::sync::Arc;

        use crate::dataset::loaders::compose::ComposeConfig;
        use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
        use aiperf_core::rng::RngRoot;
        use aiperf_core::tokenizers::TiktokenTokenizer;

        const ROWS: usize = 6;
        let (_directory, source) = fixture(ROWS);

        let build = |source: DatasetSource| async move {
            let mut registry = LoaderRegistry::new();
            registry
                .register(DatasetFormatRegistration::new(
                    Arc::new(ShareGptDatasetLoader),
                    Arc::new(ShareGptComposer),
                ))
                .expect("register sharegpt");
            registry
                .build_dataset(
                    Some("sharegpt"),
                    &LoadConfig::new(source),
                    &ComposeConfig::new("model", RngRoot::new(Some(5))),
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .expect("sharegpt build")
        };

        let from_path = build(source).await;

        // The same authored rows as inline payloads, so the two legs differ only
        // in which channel the loader hands the composer.
        let inline: Vec<Value> = (0..ROWS)
            .map(|index| {
                json!({
                    "conversations": [
                        {"from": "human", "value": format!("prompt {index} {}", "x".repeat(64))},
                        {"from": "gpt", "value": format!("completion {index} {}", "y".repeat(64))},
                        {"from": "human", "value": format!("follow-up {index} {}", "z".repeat(64))},
                        {"from": "gpt", "value": format!("answer {index} {}", "w".repeat(64))},
                    ],
                })
            })
            .collect();
        let from_inline = build(DatasetSource::Inline(json!(inline))).await;

        assert_eq!(
            from_path.conversations().len(),
            ROWS,
            "a local .jsonl build must compose one conversation per row, not zero"
        );
        assert_eq!(
            from_path.conversations(),
            from_inline.conversations(),
            "the typed path must compose the same conversations as the generic inline path"
        );
    }

    // The counting allocator is installed only under `cfg(all(test,
    // not(windows)))`, and `AIPERF_BENCH_DISABLE_ALLOC_PROBE` makes the probe a
    // no-op. Either way both samples are zero, and this test's lower-bound
    // ratio (`0.0 < 0.0`) would fail rather than skip.
    #[cfg(not(windows))]
    #[tokio::test]
    async fn typed_jsonl_load_allocates_less_than_the_generic_value_path() {
        use aiperf_core::host_probe::allocation_probe::{AllocationProbe, AllocationSample};

        // A disabled probe returns a zero sample on both legs, and this test's
        // lower-bound ratio would fail rather than skip.
        if std::env::var_os("AIPERF_BENCH_DISABLE_ALLOC_PROBE").is_some_and(|value| {
            matches!(
                value
                    .to_str()
                    .map(str::trim)
                    .map(str::to_ascii_lowercase)
                    .as_deref(),
                Some("1" | "true" | "yes" | "on")
            )
        }) {
            eprintln!("skipped: AIPERF_BENCH_DISABLE_ALLOC_PROBE disables the probe");
            return;
        }

        const ROWS_IN_FIXTURE: usize = 64;
        let (_directory, source) = fixture(ROWS_IN_FIXTURE);
        let config = LoadConfig::new(source);

        // The generic acquisition path over the same bytes: one Value tree per
        // row, which the composer would read one column out of and drop.
        let probe = AllocationProbe::start();
        let generic = crate::dataset::huggingface::load_public_rows(&config)
            .await
            .expect("generic load");
        let generic_sample = probe.finish();

        let probe = AllocationProbe::start();
        let typed = ShareGptDatasetLoader
            .load(&config)
            .await
            .expect("typed load");
        let typed_sample = probe.finish();

        assert_eq!(generic.len(), typed.len());
        let per_record =
            |sample: AllocationSample| sample.allocation_count as f64 / ROWS_IN_FIXTURE as f64;
        let generic_per_record = per_record(generic_sample);
        let typed_per_record = per_record(typed_sample);
        println!(
            "AIPERF_ALLOCATION_SAMPLE {}",
            json!({
                "path": "sharegpt_jsonl_load",
                "rows": ROWS_IN_FIXTURE,
                "messages_per_row": 4,
                "generic_allocations_per_record": generic_per_record,
                "typed_allocations_per_record": typed_per_record,
                "delta_per_record": typed_per_record - generic_per_record,
            })
        );
        // The generic path pays 4 messages x (2 map + 2 key + 2 value) plus the
        // row object, its member names, and the conversations Vec; the typed
        // path keeps one String per message plus its row box and message Vec.
        assert!(
            typed_per_record < generic_per_record / 2.0,
            "typed {typed_per_record} allocations/record should be well under half \
             the generic {generic_per_record}"
        );
    }

    /// ShareGPT pairs keep each authored `value` byte-for-byte.
    ///
    /// The oracle's `_sharegpt_prompt_completion_pairs` pairs the raw `value`
    /// strings and admits a pair whenever both are non-empty
    /// (`sharegpt.py:190-213`). It does not strip an `<image>` marker and does
    /// not trim; only `hf_conversation` normalizes message text
    /// (`hf_conversation.py:96`). Normalizing here rewrites the prompt the user
    /// authored and gives it a different input length than the oracle's for the
    /// same file.
    #[test]
    fn pairs_preserve_authored_text_verbatim() {
        let fallback = [json!({"value": " raw "}), json!({"value": " answer "})];
        let pairs = sharegpt_pairs(&fallback);
        assert_eq!(
            pairs.as_slice(),
            &[(Cow::Borrowed(" raw "), Cow::Borrowed(" answer "))]
        );
        assert!(!pairs.spilled());

        let messages = [
            Value::Null,
            json!({"from": "system", "value": "ignored"}),
            json!({"from": "human", "value": " <image> prompt "}),
            json!({"from": "gpt", "value": " answer "}),
            json!({"from": "human", "value": " "}),
            json!({"from": "gpt", "value": "kept"}),
            json!({"from": "human", "value": "dangling"}),
        ];
        let pairs = sharegpt_pairs(&messages);
        assert_eq!(
            pairs.as_slice(),
            &[
                (Cow::Borrowed(" <image> prompt "), Cow::Borrowed(" answer ")),
                (Cow::Borrowed(" "), Cow::Borrowed("kept")),
            ]
        );
        assert!(!pairs.spilled());
        assert!(sharegpt_pairs(&[json!({"value": ""}), json!({"value": "x"})]).is_empty());
    }

    /// The typed and borrowed ShareGPT paths must agree on the verbatim rule.
    #[test]
    fn typed_rows_keep_authored_text_verbatim_like_the_borrowed_rows() {
        let row = r#"{"conversations":[{"from":"human","value":"<image>\nDescribe this"},{"from":"gpt","value":"  A cat.  "},{"from":"human","value":" "},{"from":"gpt","value":"ok"}]}"#;
        let value: Value = serde_json::from_str(row).expect("fixture row is JSON");
        let borrowed = sharegpt_pairs(value["conversations"].as_array().expect("array"));
        let messages = decode_sharegpt_row(row.as_bytes()).expect("typed row decodes");
        let typed = sharegpt_pairs_owned(&messages);
        assert_eq!(
            borrowed.as_slice(),
            &[
                (
                    Cow::Borrowed("<image>\nDescribe this"),
                    Cow::Borrowed("  A cat.  ")
                ),
                (Cow::Borrowed(" "), Cow::Borrowed("ok")),
            ]
        );
        assert_eq!(typed.as_slice(), borrowed.as_slice());
    }
}
