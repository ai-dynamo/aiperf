// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SPEED-Bench prompt reconstruction: the native port of the upstream
//! `_fetch_all_turns_data` prompt builder and its generators.
//!
//! SPEED-Bench publishes placeholder text where a source dataset's terms do
//! not permit redistribution. This module re-fetches each placeholder row's
//! prompt from the source dataset named by the row and re-runs the exact
//! prompt-construction code upstream ran when assembling the benchmark:
//! same templates (byte-exact, digest-tested below), same CPython semantics
//! (via [`super::pytext`]), same NumPy/CPython RNG draws (via
//! `aiperf_core::rng::compat`), same o200k_base token accounting. The output rows
//! are what the pinned manifests in [`super::resolve`] validate against, so
//! any drift here is a manifest mismatch, not a silent content change.
//!
//! Determinism is a product contract: v1.1 HLE and StackSelect throughput rows
//! carry their source references in `src_id`, so each prompt is reconstructed
//! from immutable pinned inputs without cross-row random state. Two resolutions
//! of the same pinned config therefore produce byte-identical caches.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::future::Future;
use std::sync::Arc;

use crate::dataset::error::DatasetError;
use crate::dataset::fetch::DatasetFetcher;
use crate::dataset::huggingface::load_public_rows;
use crate::dataset::loader::{AcquisitionPolicy, DatasetSource, LoadConfig};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::redact::redact_url;
use aiperf_core::rng::compat::numpy_generator::NumpyGenerator;
use aiperf_core::tokenizers::TiktokenTokenizer;
use serde_json::{Map, Value};

use super::TURNS_PLACEHOLDER;
use super::pytext::{py_format, py_removeprefix};
use super::resolve::ResolveError;
use aiperf_core::cpython_compat::repr::{python_repr_str, value_str};

/// Marker the published dataset appends after the sentinel before the format
/// template, e.g. `TURNS_PLACEHOLDER + "\n\n" + "Summarize: {article}"`.
const PLACEHOLDER_PREFIX: &str =
    "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH\n\n";

/// Opt-in sub-phase timing for the SPEED-Bench cold resolve.
///
/// @env type: bool
/// @env default: const
/// @env description: Measurement-only diagnostic. When enabled, the SPEED-Bench resolve step emits one `info!` line per internal sub-phase (placeholder parquet fetch, gated-source preflight, each external dataset, each external URL with its byte count, the row rewrite, the cache write, and both validation passes) so a cold resolve can be attributed. Accepts pydantic's boolean spellings (1/true/t/yes/y/on, case-insensitive, no whitespace); unset or a false spelling disables it, and an unparseable value also leaves it disabled. Read once per process and cached on first use; later environment changes have no effect. It changes no product behavior and costs nothing when disabled.
const SPEEDBENCH_TIMING_ENV: &str = "AIPERF_SPEEDBENCH_TIMING";
const DEFAULT_SPEEDBENCH_TIMING: bool = false;

/// StackSelect prompt header, verbatim from upstream
/// `_generate_stackselect_prompt`: everything before the question.
const STACKSELECT_HEADER: &str = r#"
You are an AI assistant. Your job is to find out the most helpful answer to a given question.
Each time, you will be provided with a question and n answers to this question.
Each answer begins with an 'A' and a number(e.g. A4), which represents its designation.
You need to determine which answer is the most helpful one to the question.
The case sample is shown below and you should give me the answer in the format exactly the same as the sample.

However, you should NOT focus on the content of sample answer.

Sample Input (format only):

The question is given below.
XXX(The content of question)
Possible answers are given below.
A1:
XXX(The content of answer 1)
A2:
XXX(The content of answer 2)
.
.
.
An:
XXX(The content of answer n)
Now the answers are over, please decide which answer is the most helpful one to the question.
You must give me the designation of the MOST helpful answer and the reason why you choose this answer.
For every other answer, you must give me the reason why you do not choose this answer.

Sample Output (format only):

Answer: The designation of the most helpful answer.(e.g. A4 means answer 4 is the most helpful answer)
Explanation:
A4: The reason why you choose this answer.
A1: The reason why you do not choose this answer.
A2: The reason why you do not choose this answer.
.
.
.
An: The reason why you do not choose this answer.
The question is given below.
"#;

/// StackSelect answers intro, verbatim: follows `question + "\n\n"`.
const STACKSELECT_ANSWERS_INTRO: &str = "\n\nPossible answers are given below.\n";

/// StackSelect closing instruction, verbatim (note the trailing space on the
/// first line).
const STACKSELECT_END_PROMPT: &str = "Now the answers are over, please decide which answer is the most helpful one to the question. \nYou must give me the designation of the MOST helpful answer and the reason why you choose this answer.\nFor every other answer, you must give me the reason why you do not choose this answer.\n";

/// TextSort instruction block the published prompts carry, verbatim.
const TEXTSORT_ORIGINAL_INSTRUCTION: &str = "\n    You are an AI assistant. Your job is to sort multiple book sections into the correct order.\n    Each time, you will be provided with 4 pieces of text.\n    These texts form a continuous part of a book, but are provided in random order.\n    You need to find the correct order and return the answer in a string.\n    For example, if you output [4, 1, 3, 2], that means the correct order is: Part 4 -> Part 1 -> Part 3 -> Part 2.\n    You will also be provided with the neighboring paragraphs before and after the 4 pieces of texts. \n\n    The case sample is shown below and you should give me the answer in the format exactly the same as the sample. \n\n    However, you should NOT focus on the content of sample answer. \n\n    Please do NOT output any extra content. \n    Sample Input (format only): \n\n    Before: XXX (Text before the continuous book part)\n\n\n    Part 1: XXX\n\n\n    Part 2: XXX\n\n\n    Part 3: XXX\n\n\n    Part 4: XXX\n\n\n    After: XXX (Text after the continuous book part)\n\n\n    Sample Output (format only): \n\n    Answer: [4, 1, 3, 2] \n\n\n\n";

/// TextSort replacement instruction, verbatim (including upstream's "write
/// the all the parts" wording, indentation, and trailing blank line).
const TEXTSORT_NEW_INSTRUCTION: &str = r#"
You are an AI assistant. Your job is to sort multiple book sections into the correct order.
    Each time, you will be provided with 4 pieces of text.
    These texts form a continuous part of a book, but are provided in random order.
    You need to find the correct order and write the all the parts in the correct order.
    For example, if the correct order is: Part 4 -> Part 1 -> Part 3 -> Part 2, you need to answer with a continuous text of all the parts in the correct order.
    You should NOT change the text, just write it in the order it should appear.
    You will also be provided with the neighboring paragraphs before and after the 4 pieces of texts.
    You should NOT output the before and after paragraphs, just the text in the correct order.

    The case sample is shown below and you should give me the answer in the format exactly the same as the sample.

    However, you should NOT focus on the content of sample answer.

    Please do NOT output any extra content.

    Sample Input (format only):

    Before: BBB (Text before the continuous book part)


    Part 1: XXX


    Part 2: YYY


    Part 3: ZZZ


    Part 4: WWW


    After: AAA (Text after the continuous book part)

    Sample Output (format only):

   Answer:


   WWW

   XXX

   ZZZ

   YYY


"#;

/// BAMBOO dialogue-completion template, verbatim (note the two spaces after
/// "semantic integrity." and the trailing newline after `{content}`).
const WRITING_TEMPLATE: &str = r#"
I want you to act as a long dialogue completer.
Given a long dialogue(s), your objectives are:
1. Add one speaker mentioned in the past dialogue(s) at the end of the last sentence of each dialogue (between START CONTENT and END CONTENT) to complete the sentence and ensure its semantic integrity.  At here, the added word must be a person's name which appears in the dialogue.
2. Continue the dialogue(s) with one or more speakers who appeared in the dialogue(s) before. Be coherent with the previous dialogue(s) and be creative in your response.
The content of the dialogue(s) is given below.


{content}
"#;

/// ChatRAG-Bench template, verbatim (trailing space after "questions.").
const CHATRAG_TEMPLATE: &str = "Please give a full and complete answer for the questions. \n\nContext:\n{context}\n\nQuestion:\n{question}";

/// CoSER role-play template, verbatim (no trailing newline).
const COSER_TEMPLATE: &str = r#"You are {character} from {book_name}.
==={character}'s Profile===
{character_profile}
===Current Scenario===
{scenario}
===Information about the other Characters===
{other_character_profiles_str}
===Your Inner Thoughts===
{motivation}

===Requirements===
Your output should include **thought**, **speech**, and **action**. Use [your thought]
for thoughts, which others can't see, e.g. [I'm terrified, but I must appear strong.]. Use
(your action) for actions, which others can see, such as (watches silently, trying to control
her fear and anger)."#;

/// MMLU-Pro header, verbatim (literal double quotes around the answer
/// instruction).
const MMLU_HEADER: &str = r#"The following are multiple choice questions (with answers) about {subject}. Think step by step and then finish your answer with "the answer is (X)" where X is the correct letter choice.

"#;

/// Default padding text for `_pad_or_truncate_prompt`, verbatim.
const PADDING_TEXT: &str = "Answer now please.\n";

/// HLE qualitative header prefix; the category name and `":\n\n"` follow.
const HLE_HEADER_PREFIX: &str = "Please answer the question below.\n\nHere are some examples of question and answer pairs in the category of ";

/// Pinned revision of the gated `cais/hle` source dataset.
const HLE_REVISION: &str = "021a3d71f516a7ac28ceb8d284969902edf1edeb";
/// Pinned revision of `deepmind/code_contests`.
const CODE_CONTESTS_REVISION: &str = "802411c3010cb00d1b05bad57ca77365a3c699d6";
/// Pinned revision of `Helsinki-NLP/opus-100`.
const OPUS100_REVISION: &str = "805090dc28bf78897da9641cdf08b61287580df9";
/// Pinned revision of `nvidia/ChatRAG-Bench`.
const CHATRAG_REVISION: &str = "af6c7d420ddddf21f54f8ab3394bbf462aad2577";
/// Pinned revision of `TIGER-Lab/MMLU-Pro`.
const MMLU_PRO_REVISION: &str = "30527804ea8854662078e457808040d872ecdf29";

/// LiveCodeBench JSONL URLs, pinned by upstream's list literal.
///
/// The fixed length is load-bearing: [`Preparer::lcb_rows`] polls exactly one
/// future per entry, so a changed shard count is a compile error rather than a
/// silent serial fallback.
const LCB_URLS: &[&str; 6] = &[
    "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test.jsonl",
    "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test2.jsonl",
    "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test3.jsonl",
    "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test4.jsonl",
    "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test5.jsonl",
    "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl",
];

/// RoleBench role-profile descriptions URL, pinned by upstream.
const ROLEBENCH_ROLES_URL: &str = "https://huggingface.co/datasets/ZenMoore/RoleBench/raw/a57ed54f9613921e4a5f1b63601a558cd5acf971/profiles-eng/desc.json";

/// External dataset identifiers, in upstream's dispatch order. Dispatch is a
/// first-match-wins substring test on each row's `source`, mirroring the
/// upstream `elif` chain; order matters when one identifier is a substring of
/// another's source URL (e.g. `ZenMoore/RoleBench` precedes the roles-only
/// entry, which is never dispatched on).
mod source_names {
    pub(crate) const BAMBOO: &str = "RUCAIBox/BAMBOO";
    pub(crate) const CNN: &str = "abisee/cnn_dailymail";
    pub(crate) const HLE: &str = "cais/hle";
    pub(crate) const LCB: &str = "livecodebench/code_generation_lite";
    pub(crate) const CODE_CONTESTS: &str = "deepmind/code_contests";
    pub(crate) const MTBENCH: &str = "mtbench101/mt-bench-101";
    pub(crate) const OPUS100: &str = "Helsinki-NLP/opus-100";
    pub(crate) const CHATRAG: &str = "nvidia/ChatRAG-Bench";
    pub(crate) const MMLU_PRO: &str = "TIGER-Lab/MMLU-Pro";
    pub(crate) const STACKSELECT: &str = "AdaLEval/stackselect";
    pub(crate) const TEXTSORT: &str = "AdaLEval/textsort";
    pub(crate) const ROLEBENCH: &str = "ZenMoore/RoleBench";
    pub(crate) const ROLEBENCH_ROLES: &str = "ZenMoore/RoleBench/roles";
    pub(crate) const COSER: &str = "Neph0s/CoSER";
}

/// An external dataset as upstream's `_get_external_dataset` returns it.
///
/// HF `datasets` rows and pandas records both become row vectors; the
/// RoleBench roles JSON is an object keyed by role name.
#[derive(Debug)]
enum ExternalData {
    /// Row-oriented data (HF Dataset, pandas DataFrame, JSONL file).
    Rows(Vec<Value>),
    /// The RoleBench `desc.json` object: role name -> profile description.
    Object(Map<String, Value>),
}

/// The per-config resolver: loads external datasets on demand, memoizes them
/// under upstream's cache keys, and rewrites each placeholder row in place.
pub(crate) struct Preparer {
    /// The SPEED-Bench config being resolved (`qualitative`, `throughput_1k`,
    /// ...); upstream's `speed_config`, consulted by the HLE and
    /// token-budgeted arms.
    config: String,
    /// Byte fetcher shared with the resolve step (URL and HF paths).
    fetcher: Arc<dyn DatasetFetcher>,
    /// Optional HuggingFace token, forwarded to every external fetch.
    bearer_token: Option<String>,
    /// The resolve step's acquisition policy, applied to every external
    /// source: a cache-only resolution reads Hugging Face sources from the
    /// verified hub cache alone and refuses a direct URL source unfetched.
    acquisition: AcquisitionPolicy,
    /// Memoized external datasets under upstream's `{dataset}_{config_name}`
    /// keys, so repeated rows from one source fetch once. This map belongs to
    /// one resolution invocation and is never shared across configs.
    external: HashMap<String, ExternalData>,
    /// First-match row indices over memoized external datasets, keyed by
    /// `(external key + arm, field name)` and built on first use. Every
    /// placeholder row resolves its source row through one of these, so the
    /// lookup must not rescan the external dataset per row.
    row_index: HashMap<(String, String), HashMap<String, usize>>,
    /// o200k_base, upstream's `tiktoken.get_encoding("o200k_base")`.
    tokenizer: TiktokenTokenizer,
}

/// Whether the measurement-only SPEED-Bench resolve sub-phase timing is on.
///
/// `AIPERF_DATASET_TIMING` records `read_rows` as one span for the whole
/// acquisition, so the cold resolve's internal steps (placeholder parquet,
/// preflight, each external dataset, each external URL, cache write, and
/// validation) are invisible in the artifact. Enabling
/// `AIPERF_SPEEDBENCH_TIMING` emits one `info!` line per step so a cold run can
/// be attributed without changing what the product does. Off by default; the
/// check is cached.
pub(crate) fn speedbench_timing_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        aiperf_core::env::read_raw(SPEEDBENCH_TIMING_ENV)
            .ok()
            .flatten()
            .as_deref()
            .and_then(aiperf_core::env::python_bool_spelling)
            .unwrap_or(DEFAULT_SPEEDBENCH_TIMING)
    })
}

/// A measurement-only sub-phase timer.
///
/// Construction reads the clock only when the toggle is on, and [`Self::step`]
/// evaluates its detail closure only when the toggle is on, so the default
/// path pays neither a clock read nor a `format!`. The clock is the
/// clock-runtime process anchor, the same timeline `dataset-load-timings.json`
/// uses, so a sub-phase duration is directly comparable to the artifact's
/// `read_rows` span.
pub(crate) struct SpeedbenchTimer(Option<i64>);

impl SpeedbenchTimer {
    /// Start a sub-phase timer (a no-op unless the toggle is on).
    pub(crate) fn start() -> Self {
        Self(speedbench_timing_enabled().then(aiperf_core::clock::process_elapsed_ns))
    }

    /// Emit one sub-phase record; `detail` runs only when timing is enabled.
    pub(crate) fn step(self, step: &str, detail: impl FnOnce() -> String) {
        if let Some(started) = self.0 {
            let elapsed_ns = aiperf_core::clock::process_elapsed_ns() - started;
            tracing::info!(
                target: "aiperf::speedbench_timing",
                step,
                detail = %detail(),
                ms = elapsed_ns as f64 / 1e6,
                "speedbench resolve sub-phase"
            );
        }
    }
}

impl Preparer {
    /// Construct a resolver for one pinned config, sharing the resolve step's
    /// fetcher, credentials and acquisition policy so host policy and auth
    /// apply uniformly.
    pub(crate) fn new(
        config: &str,
        fetcher: Arc<dyn DatasetFetcher>,
        bearer_token: Option<&str>,
        acquisition: AcquisitionPolicy,
    ) -> Self {
        Self {
            config: config.to_string(),
            fetcher,
            bearer_token: bearer_token.map(str::to_string),
            acquisition,
            external: HashMap::new(),
            row_index: HashMap::new(),
            tokenizer: TiktokenTokenizer::builtin(),
        }
    }

    /// Rewrite every placeholder row in `rows`, in pinned order.
    ///
    /// Every v1.1 arm is row-local, so a tier and the whole config produce the
    /// same bytes for the tier's rows regardless of unrelated preceding rows.
    pub(crate) async fn resolve_rows(
        &mut self,
        rows: &mut [Value],
    ) -> std::result::Result<(), ResolveError> {
        for row in rows.iter_mut() {
            self.resolve_row(row).await?;
        }
        Ok(())
    }

    /// Resolve one row in place; rows without placeholder text pass through.
    async fn resolve_row(&mut self, row: &mut Value) -> Result<(), DatasetError> {
        let turns = turns_of(row)?;
        if turns.is_empty() {
            // Upstream: `turns[0]` on an empty list raises IndexError.
            return Err(DatasetError::Validation(
                "IndexError: list index out of range".to_string(),
            ));
        }
        if !turns[0].starts_with(TURNS_PLACEHOLDER) {
            return Ok(());
        }
        let source = field_str(row, "source")?;
        let src_id = field_str(row, "src_id")?;
        let turn_count = turns.len();
        let template = py_removeprefix(turns[0].as_str(), PLACEHOLDER_PREFIX).to_string();
        let new_turns = if source.contains(source_names::BAMBOO) {
            self.bamboo_turns(&src_id, &source).await?
        } else if source.contains(source_names::CNN) {
            self.cnn_turns(&src_id, &template).await?
        } else if source.contains(source_names::HLE) {
            self.hle_turns(&src_id).await?
        } else if source.contains(source_names::LCB) {
            self.lcb_turns(&src_id, &template).await?
        } else if source.contains(source_names::CODE_CONTESTS) {
            self.code_contests_turns(&src_id, &template).await?
        } else if source.contains(source_names::MTBENCH) {
            self.mtbench_turns(&src_id, &source).await?
        } else if source.contains(source_names::OPUS100) {
            self.opus100_turns(&src_id, &template).await?
        } else if source.contains(source_names::CHATRAG) {
            self.chatrag_turns(&src_id).await?
        } else if source.contains(source_names::MMLU_PRO) {
            let sub_category = field_str(row, "sub_category")?;
            self.mmlu_pro_turns(&src_id, &sub_category).await?
        } else if source.contains(source_names::STACKSELECT) {
            self.stackselect_turns(&src_id, &source).await?
        } else if source.contains(source_names::TEXTSORT) {
            self.textsort_turns(&src_id, &source).await?
        } else if source.contains(source_names::ROLEBENCH) {
            self.rolebench_turns(&src_id, &source, &template, turn_count)
                .await?
        } else if source.contains(source_names::COSER) {
            self.coser_turns(&src_id, &source).await?
        } else {
            // Upstream's chain has no terminal `else`: an unrecognised source
            // leaves the placeholder in place and the resolve step's
            // unresolved-row rejection reports it.
            return Ok(());
        };
        set_turns(row, new_turns);
        Ok(())
    }

    /// Load and memoize an external dataset under upstream's cache key.
    async fn ensure_external(
        &mut self,
        dataset: &str,
        config_name: &str,
    ) -> Result<(), DatasetError> {
        let key = format!("{dataset}_{config_name}");
        if self.external.contains_key(&key) {
            return Ok(());
        }
        let timer = SpeedbenchTimer::start();
        let data = load_external_with_retries(
            dataset,
            config_name,
            || self.load_external(dataset, config_name),
            aiperf_core::clock::sleep_ns,
        )
        .await
        .map_err(|error| {
            // Name the dataset and config so the resolve step's gated-source
            // diagnostic recognizes a `cais/hle` failure from the wrapped text.
            // A URL config name is redacted: it is identity on a
            // credential-free name and strips any authored userinfo.
            DatasetError::Validation(format!(
                "loading external dataset {dataset} ({}): {error}",
                redact_url(config_name)
            ))
        })?;
        timer.step("external_dataset", || {
            format!("{dataset} ({})", redact_url(config_name))
        });
        self.external.insert(key, data);
        Ok(())
    }

    /// Upstream's `DATASETS_AND_LOADERS_FUNCTIONS`: one loader per dataset.
    async fn load_external(
        &self,
        dataset: &str,
        config_name: &str,
    ) -> Result<ExternalData, DatasetError> {
        match dataset {
            // BAMBOO, MT-Bench-101, StackSelect, TextSort and CoSER-as-JSON all
            // load a JSON/JSONL URL as the "test" split.
            source_names::BAMBOO
            | source_names::MTBENCH
            | source_names::STACKSELECT
            | source_names::TEXTSORT => {
                Ok(ExternalData::Rows(self.fetch_url_rows(config_name).await?))
            }
            source_names::CNN => Ok(ExternalData::Rows(
                self.hf_rows(dataset, config_name, None).await?,
            )),
            source_names::HLE => Ok(ExternalData::Rows(
                self.hf_rows(dataset, "default", Some(HLE_REVISION)).await?,
            )),
            source_names::LCB => Ok(ExternalData::Rows(self.lcb_rows().await?)),
            source_names::CODE_CONTESTS => Ok(ExternalData::Rows(
                self.hf_rows(dataset, "default", Some(CODE_CONTESTS_REVISION))
                    .await?,
            )),
            source_names::OPUS100 => Ok(ExternalData::Rows(
                self.hf_rows(dataset, config_name, Some(OPUS100_REVISION))
                    .await?,
            )),
            source_names::CHATRAG => {
                let mut rows = Vec::new();
                for config in ["hybridial", "sqa"] {
                    rows.extend(
                        self.hf_rows(dataset, config, Some(CHATRAG_REVISION))
                            .await?,
                    );
                }
                Ok(ExternalData::Rows(rows))
            }
            source_names::MMLU_PRO => Ok(ExternalData::Rows(
                self.hf_rows(dataset, "default", Some(MMLU_PRO_REVISION))
                    .await?,
            )),
            // RoleBench's per-config test.jsonl is a pandas `read_json(...,
            // lines=True)` target; the roles profiles are a plain JSON object.
            source_names::ROLEBENCH => {
                Ok(ExternalData::Rows(self.fetch_url_rows(config_name).await?))
            }
            source_names::ROLEBENCH_ROLES => {
                self.refuse_cache_only_url(config_name)?;
                let bytes = self
                    .fetcher
                    .fetch(config_name, config_name, self.bearer_token.as_deref())
                    .await?;
                let value: Value = serde_json::from_slice(&bytes)?;
                match value {
                    Value::Object(map) => Ok(ExternalData::Object(map)),
                    other => Ok(ExternalData::Rows(vec![other])),
                }
            }
            // The cache key is the original `tree`-form source; the loader
            // fetches the `raw` form, exactly like upstream.
            source_names::COSER => {
                let url = format!("{}/test/test_set.json", config_name.replace("tree", "raw"));
                Ok(ExternalData::Rows(self.fetch_url_rows(&url).await?))
            }
            other => Err(DatasetError::Validation(format!(
                "SPEED-Bench source {other} has no loader"
            ))),
        }
    }

    /// Rows of a HuggingFace dataset through the shared fetcher, mirroring
    /// `load_dataset(..., split="test", revision=...)`.
    async fn hf_rows(
        &self,
        dataset: &str,
        config: &str,
        revision: Option<&str>,
    ) -> Result<Vec<Value>, DatasetError> {
        let mut source = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: dataset.to_string(),
            config: config.to_string(),
            split: "test".to_string(),
            max_rows: None,
            revision: revision.map(str::to_string),
        });
        source.fetcher = Arc::clone(&self.fetcher);
        source.bearer_token = self.bearer_token.clone();
        // Under a cache-only policy this reads the verified hub cache alone and
        // refuses an unpinned or uncached source instead of fetching it. The
        // policy also owns the resolver's Hub endpoint, so this child requests
        // the host-selected authority rather than ambient `HF_ENDPOINT`.
        source.acquisition = self.acquisition.clone();
        // These external sources are Hugging Face datasets too, so the
        // operator-selectable acquisition route applies to them exactly as it
        // does to a public dataset: an invalid value fails here, `artifact`
        // fails closed on an unpinned source, and `auto` picks the artifacts
        // for a text-only corpus.
        source.hf_route = aiperf_core::config::model::dataset::hf_route_from_env()
            .map_err(|error| DatasetError::Validation(error.to_string()))?;
        let timer = SpeedbenchTimer::start();
        let rows = load_public_rows(&source).await?;
        timer.step("hf_rows", || {
            format!("{dataset} ({config}) {} rows", rows.len())
        });
        Ok(rows.into_iter().map(|row| row.value).collect())
    }

    /// Refuse a direct URL source under a cache-only policy, before the
    /// fetcher is touched.
    ///
    /// A URL body has no verified cache identity (no pinned revision or digest
    /// proves a stored copy is the published bytes), so a cache-only
    /// resolution can neither serve nor fetch it. The diagnostic names the
    /// redacted URL, never authored credentials.
    fn refuse_cache_only_url(&self, url: &str) -> Result<(), DatasetError> {
        if !self.acquisition.is_cache_only() {
            return Ok(());
        }
        // The resolve step appends the remedy (resolve online once, or
        // pre-stage the resolved cache) to every cache-only failure.
        Err(DatasetError::Validation(format!(
            "offline mode: SPEED-Bench source URL {:?} cannot be acquired under the cache-only \
             acquisition policy",
            redact_url(url)
        )))
    }

    /// Rows of a JSON or JSONL URL. A whole-body JSON array yields its
    /// elements (HF `load_dataset("json", ...)` on a JSON array); anything
    /// else is parsed line by line (JSONL and pandas `read_json(lines=True)`).
    async fn fetch_url_rows(&self, url: &str) -> Result<Vec<Value>, DatasetError> {
        self.refuse_cache_only_url(url)?;
        let timer = SpeedbenchTimer::start();
        let bytes = self
            .fetcher
            .fetch(url, url, self.bearer_token.as_deref())
            .await?;
        let byte_len = bytes.len();
        let rows = parse_rows(&bytes)?;
        timer.step("fetch_url", || {
            format!("{} {byte_len} bytes {} rows", redact_url(url), rows.len())
        });
        Ok(rows)
    }

    /// Rows of every LiveCodeBench shard, fetched concurrently.
    ///
    /// The shards are independent: each is fetched by its own URL into the
    /// fetcher's cache and no RNG is drawn, so completion order cannot affect
    /// the bytes. The six futures are polled together on the caller's task and
    /// their rows are concatenated in `LCB_URLS` order, so the result is the
    /// same sequence the serial loop produced. The first failure in that order
    /// is the error returned, so a failing shard surfaces exactly the error the
    /// serial loop did; unlike the serial loop, a failure does not stop the
    /// remaining shards from being fetched, which only warms the fetcher's
    /// content-addressed cache and cannot change a successful result.
    ///
    /// Concurrency is bounded by the shard count itself: `LCB_URLS` is a fixed
    /// six-entry constant, so the bound is fixed and cannot grow with input.
    async fn lcb_rows(&self) -> Result<Vec<Value>, DatasetError> {
        let [first, second, third, fourth, fifth, sixth] = LCB_URLS;
        let (first, second, third, fourth, fifth, sixth) = tokio::join!(
            self.fetch_url_rows(first),
            self.fetch_url_rows(second),
            self.fetch_url_rows(third),
            self.fetch_url_rows(fourth),
            self.fetch_url_rows(fifth),
            self.fetch_url_rows(sixth),
        );
        let mut rows = Vec::new();
        for shard in [first, second, third, fourth, fifth, sixth] {
            rows.extend(shard?);
        }
        Ok(rows)
    }

    /// Borrow the row vector of a loaded external dataset.
    fn external_rows(&self, dataset: &str, config_name: &str) -> Result<&[Value], DatasetError> {
        external_rows(&self.external, &external_key(dataset, config_name))
    }

    /// `.iloc[0]` of a memoized external frame, resolved through the
    /// first-match row index built once per `(dataset, field)`.
    fn find_external_row(
        &mut self,
        key: &str,
        field: &str,
        value: &str,
    ) -> Result<Value, DatasetError> {
        let rows = external_rows(&self.external, key)?;
        let index_key = (key.to_string(), field.to_string());
        if !self.row_index.contains_key(&index_key) {
            self.row_index
                .insert(index_key.clone(), first_match_index(rows, field));
        }
        let index = self.row_index.get(&index_key).ok_or_else(|| {
            DatasetError::Validation(format!("external dataset {key} ({field}) has no row index"))
        })?;
        find_row(rows, index, value)
    }
}

/// Whether the fetch failure is the oracle's `TimeoutError` retry case.
///
/// The shared dataset fetcher preserves socket timeouts as `TimeoutError` in
/// its diagnostic. Other transient conditions (429, 5xx, connection resets)
/// deliberately do not enter this source-level retry loop.
fn is_timeout_error(error: &DatasetError) -> bool {
    match error {
        DatasetError::Validation(message) | DatasetError::Transient(message) => {
            message.contains("TimeoutError")
        }
        DatasetError::Io(error) => error.kind() == std::io::ErrorKind::TimedOut,
        DatasetError::Download(error) => error.error_type == "TimeoutError",
        _ => false,
    }
}

/// Load one complete external source, retrying only timeouts as Gym v1.1 does:
/// at most three attempts, waiting five seconds after attempt one and ten after
/// attempt two. Lower-level HTTP retries do not replace this whole-load retry.
async fn load_external_with_retries<F, Fut, S, SleepFut>(
    dataset: &str,
    config_name: &str,
    mut load: F,
    mut sleep: S,
) -> Result<ExternalData, DatasetError>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<ExternalData, DatasetError>>,
    S: FnMut(i64) -> SleepFut,
    SleepFut: Future<Output = ()>,
{
    // A direct source's config name is its URL. Every log field below takes
    // the redacted form, so authored userinfo or a sensitive query parameter
    // never reaches a retry warning or the final error.
    let config_name = redact_url(config_name);
    let config_name = config_name.as_str();
    for (attempt, delay_seconds) in [5_i64, 10].into_iter().enumerate() {
        match load().await {
            Ok(data) => return Ok(data),
            Err(error) if is_timeout_error(&error) => {
                tracing::warn!(
                    dataset,
                    config_name,
                    attempt = attempt + 1,
                    delay_seconds,
                    "SPEED-Bench source download timed out; retrying"
                );
                sleep(delay_seconds * 1_000_000_000).await;
            }
            Err(error) => return Err(error),
        }
    }
    match load().await {
        Ok(data) => Ok(data),
        Err(error) if is_timeout_error(&error) => {
            tracing::error!(
                dataset,
                config_name,
                attempt = 3,
                "SPEED-Bench source download timed out after all attempts"
            );
            Err(error)
        }
        Err(error) => Err(error),
    }
}

/// Parse fetched bytes as a JSON array or as JSONL.
fn parse_rows(bytes: &[u8]) -> Result<Vec<Value>, DatasetError> {
    if let Ok(value) = serde_json::from_slice::<Value>(bytes) {
        return Ok(match value {
            Value::Array(rows) => rows,
            other => vec![other],
        });
    }
    let mut rows = Vec::new();
    for line in bytes.split(|byte| *byte == b'\n') {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        rows.push(serde_json::from_slice::<Value>(line)?);
    }
    Ok(rows)
}

/// The per-source resolution arms, one per `elif` in upstream's
/// `_fetch_all_turns_data`. Each consumes the row's `src_id`/`source` and
/// returns the replacement turn list.
impl Preparer {
    /// BAMBOO: every `_N` group in the src_id selects a dialogue from the
    /// source JSON; their contents are concatenated into one writing prompt.
    async fn bamboo_turns(
        &mut self,
        src_id: &str,
        source: &str,
    ) -> Result<Vec<String>, DatasetError> {
        let num_tokens = num_tokens_from_config(&self.config)?;
        let src_ids = underscore_ints(src_id);
        self.ensure_external(source_names::BAMBOO, source).await?;
        let contents: Vec<String> = {
            let rows = self.external_rows(source_names::BAMBOO, source)?;
            select_rows(rows, &src_ids)?
                .into_iter()
                .map(|row| field_str(&row, "content"))
                .collect::<Result<Vec<String>, DatasetError>>()?
        };
        let prompt =
            pad_or_truncate_prompt(&self.tokenizer, &writing_prompt(&contents)?, num_tokens)?;
        Ok(vec![prompt])
    }

    /// CNN/DailyMail: substitute the article text into the template.
    async fn cnn_turns(
        &mut self,
        src_id: &str,
        template: &str,
    ) -> Result<Vec<String>, DatasetError> {
        self.ensure_external(source_names::CNN, "3.0.0").await?;
        let row =
            self.find_external_row(&external_key(source_names::CNN, "3.0.0"), "id", src_id)?;
        let article = field_str(&row, "article")?;
        Ok(vec![py_format(template, &[("article", &article)])?])
    }

    /// HLE: qualitative rows take the question text. Throughput `src_id` JSON
    /// names the target, explicit demonstrations, and demonstration-token
    /// cutoff; no row order or random draw affects the prompt.
    async fn hle_turns(&mut self, src_id: &str) -> Result<Vec<String>, DatasetError> {
        if self.config.contains("qualitative") {
            self.ensure_external(source_names::HLE, "test").await?;
            let row =
                self.find_external_row(&external_key(source_names::HLE, "test"), "id", src_id)?;
            let question = field_str(&row, "question")?;
            return Ok(vec![question]);
        }
        if !self.config.contains("throughput") {
            return Err(DatasetError::Validation(format!(
                "ValueError: Invalid speed_config: {}",
                self.config
            )));
        }
        let fields: Value = serde_json::from_str(src_id)?;
        let target = field_str(&fields, "target")?;
        let demo_ids = field_str_array(&fields, "demos")?;
        let tokens_value = field(&fields, "tokens")?;
        let context_tokens = tokens_value
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| type_error(py_type_name(tokens_value), "int"))?;
        self.ensure_external(source_names::HLE, "test").await?;
        let example =
            self.find_external_row(&external_key(source_names::HLE, "test"), "id", &target)?;
        let mut demonstrations = Vec::with_capacity(demo_ids.len());
        for id in demo_ids {
            demonstrations.push(self.find_external_row(
                &external_key(source_names::HLE, "test"),
                "id",
                &id,
            )?);
        }
        let prompt = hle_prompt(&self.tokenizer, &example, &demonstrations, context_tokens)?;
        let num_tokens = num_tokens_from_config(&self.config)?;
        let actual_tokens = self.tokenizer.encode(&prompt)?.len();
        if !(num_tokens - 1..=num_tokens).contains(&actual_tokens) {
            return Err(DatasetError::Validation(format!(
                "HLE prompt for {src_id} has {actual_tokens} tokens; expected {} to {num_tokens}",
                num_tokens - 1
            )));
        }
        Ok(vec![prompt])
    }

    /// LiveCodeBench: substitute the problem statement and starter code.
    async fn lcb_turns(
        &mut self,
        src_id: &str,
        template: &str,
    ) -> Result<Vec<String>, DatasetError> {
        self.ensure_external(source_names::LCB, "test").await?;
        let row = self.find_external_row(
            &external_key(source_names::LCB, "test"),
            "question_id",
            src_id,
        )?;
        let question = field_str(&row, "question_content")?;
        let starter_code = field_str(&row, "starter_code")?;
        Ok(vec![py_format(
            template,
            &[("question", &question), ("starter_code", &starter_code)],
        )?])
    }

    /// CodeContests: substitute the problem description.
    async fn code_contests_turns(
        &mut self,
        src_id: &str,
        template: &str,
    ) -> Result<Vec<String>, DatasetError> {
        self.ensure_external(source_names::CODE_CONTESTS, "test")
            .await?;
        let row = self.find_external_row(
            &external_key(source_names::CODE_CONTESTS, "test"),
            "name",
            src_id,
        )?;
        let question = field_str(&row, "description")?;
        Ok(vec![py_format(template, &[("question", &question)])?])
    }

    /// MT-Bench-101: the turns are the user messages of the selected
    /// conversation's history.
    async fn mtbench_turns(
        &mut self,
        src_id: &str,
        source: &str,
    ) -> Result<Vec<String>, DatasetError> {
        self.ensure_external(source_names::MTBENCH, source).await?;
        let id_part = src_id.rsplit('_').nth(0).unwrap_or_default();
        let index = parse_python_int(id_part)?;
        let history = {
            let rows = self.external_rows(source_names::MTBENCH, source)?;
            field_array(py_index(rows, index)?, "history")?
        };
        let mut turns = Vec::with_capacity(history.len());
        for entry in history {
            turns.push(field_str(entry, "user")?);
        }
        Ok(turns)
    }

    /// OPUS-100: the src_id carries the language-pair config; v1.1 selects
    /// the source-language string from the translation object.
    async fn opus100_turns(
        &mut self,
        src_id: &str,
        template: &str,
    ) -> Result<Vec<String>, DatasetError> {
        let parts: Vec<&str> = src_id.split('_').collect();
        if parts.len() != 3 {
            // CPython's three-way unpack raises ValueError on any other arity.
            return Err(DatasetError::Validation(format!(
                "ValueError: too many values to unpack (expected 3): {}",
                python_repr_str(src_id)
            )));
        }
        let config_name = parts[1];
        let index = parse_python_int(parts[2])?;
        self.ensure_external(source_names::OPUS100, config_name)
            .await?;
        let question = {
            let rows = self.external_rows(source_names::OPUS100, config_name)?;
            let row = py_index(rows, index)?;
            let source_language = config_name
                .split_once('-')
                .map_or(config_name, |(source, _)| source);
            field_str(field(row, "translation")?, source_language)?
        };
        Ok(vec![py_format(template, &[("question", &question)])?])
    }

    /// ChatRAG-Bench: one formatted first turn plus the remaining user
    /// questions, verbatim.
    async fn chatrag_turns(&mut self, src_id: &str) -> Result<Vec<String>, DatasetError> {
        // Upstream's cache key is the Python list literal, and the two
        // configs are concatenated into one row vector.
        const CHATRAG_KEY: &str = "nvidia/ChatRAG-Bench_['hybridial', 'sqa']";
        self.ensure_external(source_names::CHATRAG, "['hybridial', 'sqa']")
            .await?;
        let id_part = src_id.rsplit('_').nth(0).unwrap_or_default();
        let index = parse_python_int(id_part)?;
        let rows = match self.external.get(CHATRAG_KEY) {
            Some(ExternalData::Rows(rows)) => rows,
            _ => {
                return Err(DatasetError::Validation(format!(
                    "external dataset {CHATRAG_KEY} is not loaded as rows"
                )));
            }
        };
        let row = py_index(rows, index)?.clone();
        chatrag_prompt(&row)
    }

    /// MMLU-Pro: v1.1 groups by `(source index // 2, category)` and resolves
    /// the parsed `mmlu_pro_(group, 'category')` tuple.
    async fn mmlu_pro_turns(
        &mut self,
        src_id: &str,
        sub_category: &str,
    ) -> Result<Vec<String>, DatasetError> {
        self.ensure_external(source_names::MMLU_PRO, "test").await?;
        let (group, category) = parse_mmlu_pro_src_id(src_id)?;
        let selected = {
            let rows = self.external_rows(source_names::MMLU_PRO, "test")?;
            let mut selected = Vec::new();
            for row in rows.iter().skip(group * 2).take(2) {
                if field_str(row, "category")? == category {
                    selected.push(row.clone());
                }
            }
            selected
        };
        mmlu_pro_prompt(&selected, sub_category)
    }

    /// StackSelect: v1.1 `src_id` JSON selects one source row and an explicit
    /// ordered list of answer positions.
    async fn stackselect_turns(
        &mut self,
        src_id: &str,
        source: &str,
    ) -> Result<Vec<String>, DatasetError> {
        let num_tokens = num_tokens_from_config(&self.config)?;
        let fields: Value = serde_json::from_str(src_id)?;
        let row_value = field(&fields, "row")?;
        let row_index = row_value
            .as_i64()
            .ok_or_else(|| type_error(py_type_name(row_value), "int"))?;
        let answer_indices = field_array(&fields, "answers")?;
        self.ensure_external(source_names::STACKSELECT, source)
            .await?;
        let prompt = {
            let rows = self.external_rows(source_names::STACKSELECT, source)?;
            let row = py_index(rows, row_index)?;
            let all_answers = field_str_array(row, "all_answers")?;
            let mut answers = Vec::with_capacity(answer_indices.len());
            for index in answer_indices {
                let index = index
                    .as_i64()
                    .ok_or_else(|| type_error(py_type_name(index), "int"))?;
                answers.push(py_index(&all_answers, index)?.clone());
            }
            stackselect_prompt(&field_str(row, "question")?, &answers)
        };
        Ok(vec![pad_or_truncate_prompt(
            &self.tokenizer,
            &prompt,
            num_tokens,
        )?])
    }

    /// TextSort: swap the instruction block, then fit the token budget.
    async fn textsort_turns(
        &mut self,
        src_id: &str,
        source: &str,
    ) -> Result<Vec<String>, DatasetError> {
        let num_tokens = num_tokens_from_config(&self.config)?;
        self.ensure_external(source_names::TEXTSORT, source).await?;
        let index_text = src_id.split('_').nth(1).ok_or_else(|| {
            DatasetError::Validation("IndexError: list index out of range".to_string())
        })?;
        let index = parse_python_int(index_text)?;
        let (prompt, part_four) = {
            let rows = self.external_rows(source_names::TEXTSORT, source)?;
            let row = py_index(rows, index)?;
            let prompt = field_str(row, "prompt")?;
            let part_four = if num_tokens == 100_000 {
                let chapters = field_str_array(row, "chapters")?;
                Some(py_index(&chapters, 3)?.clone())
            } else {
                None
            };
            (prompt, part_four)
        };
        let prompt = textsort_prompt(&prompt);
        let fitted = match part_four {
            Some(part_four) => {
                trim_textsort_prompt(&self.tokenizer, &prompt, &part_four, num_tokens)?
            }
            None => pad_or_truncate_prompt(&self.tokenizer, &prompt, num_tokens)?,
        };
        Ok(vec![fitted])
    }

    /// RoleBench: the role profile plus every question of the selected
    /// conversation slice, with the role-name prefix stripped from follow-ups.
    async fn rolebench_turns(
        &mut self,
        src_id: &str,
        source: &str,
        template: &str,
        turn_count: usize,
    ) -> Result<Vec<String>, DatasetError> {
        let config_name = src_id.split('_').nth(1).ok_or_else(|| {
            DatasetError::Validation("IndexError: list index out of range".to_string())
        })?;
        let test_url = format!(
            "{}/{config_name}/role_specific/test.jsonl",
            source.replace("tree", "raw")
        );
        self.ensure_external(source_names::ROLEBENCH, &test_url)
            .await?;
        self.ensure_external(source_names::ROLEBENCH_ROLES, ROLEBENCH_ROLES_URL)
            .await?;
        // Upstream truncates the id list to the placeholder-turn count: one
        // turn per selected conversation, follow-ups chained inside each.
        let src_ids: Vec<i64> = underscore_ints(src_id)
            .into_iter()
            .take(turn_count)
            .collect();
        let selected = {
            let rows = self.external_rows(source_names::ROLEBENCH, &test_url)?;
            select_rows(rows, &src_ids)?
        };
        let first = selected.first().ok_or_else(|| {
            DatasetError::Validation(
                "IndexError: single positional indexer is out-of-bounds".to_string(),
            )
        })?;
        let role_name = field_str(first, "role")?;
        let description = {
            let key = format!("{}_{ROLEBENCH_ROLES_URL}", source_names::ROLEBENCH_ROLES);
            match self.external.get(&key) {
                Some(ExternalData::Object(map)) => {
                    map.get(&role_name).ok_or_else(|| key_error(&role_name))?
                }
                _ => {
                    return Err(DatasetError::Validation(format!(
                        "external dataset {key} is not loaded as an object"
                    )));
                }
            }
        };
        let role_description_and_catchphrases = value_str(description);
        let first_turn = format!(
            "{}\n{}",
            py_format(
                template,
                &[
                    ("role_name", &role_name),
                    (
                        "role_description_and_catchphrases",
                        &role_description_and_catchphrases
                    ),
                ],
            )?,
            field_str(first, "question")?,
        );
        let mut turns = vec![first_turn];
        let comma_prefix = format!("{role_name}, ");
        let inverted_prefix = format!(" {role_name},");
        // Upstream slices the selected rows' `question` column (`iloc[1:]`),
        // not the elements of a per-row list: each row carries one scalar
        // question, and every selected conversation after the first
        // contributes its question as a follow-up turn.
        for row in selected.iter().skip(1) {
            let text = field_str(row, "question")?;
            turns.push(
                py_removeprefix(py_removeprefix(&text, &comma_prefix), &inverted_prefix)
                    .to_string(),
            );
        }
        Ok(turns)
    }

    /// CoSER: one role-play prompt for the selected book, with a fresh
    /// per-row RNG choosing the point-of-view character.
    async fn coser_turns(
        &mut self,
        src_id: &str,
        source: &str,
    ) -> Result<Vec<String>, DatasetError> {
        self.ensure_external(source_names::COSER, source).await?;
        let index_text = src_id.split('_').nth(1).ok_or_else(|| {
            DatasetError::Validation("IndexError: list index out of range".to_string())
        })?;
        let index = parse_python_int(index_text)?;
        let row = {
            let rows = self.external_rows(source_names::COSER, source)?;
            py_index(rows, index)?.clone()
        };
        coser_prompt(&row)
    }
}

// ---------------------------------------------------------------------------
// Prompt generators: one free function per upstream `_generate_*`, with the
// tokenizer and RNG passed in so the stateful pieces stay visible.
// ---------------------------------------------------------------------------

/// `_generate_writing_prompt`: concatenate the selected BAMBOO contents into
/// the dialogue-completion template.
fn writing_prompt(contents: &[String]) -> Result<String, DatasetError> {
    let mut joined = String::new();
    for (index, content) in contents.iter().enumerate() {
        if index > 0 {
            joined.push_str("\n\n");
        }
        let _ = write!(
            joined,
            "START CONTENT {}\n\n{content}\n\nEND CONTENT",
            index + 1
        );
    }
    py_format(WRITING_TEMPLATE, &[("content", &joined)])
}

/// `_generate_chatrag_bench_prompt`: first question formatted with the joined
/// contexts, remaining user questions verbatim.
fn chatrag_prompt(row: &Value) -> Result<Vec<String>, DatasetError> {
    let ctxs = field_array(row, "ctxs")?;
    let mut context = String::new();
    for (index, ctx) in ctxs.iter().enumerate() {
        if index > 0 {
            context.push_str("\n\n");
        }
        context.push_str(&field_str(ctx, "text")?);
    }
    let messages = field_array(row, "messages")?;
    let mut questions = Vec::new();
    for message in messages {
        if message.get("role").and_then(Value::as_str) == Some("user") {
            questions.push(field_str(message, "content")?);
        }
    }
    let first = questions.first().ok_or_else(|| {
        DatasetError::Validation("IndexError: list index out of range".to_string())
    })?;
    let mut turns = vec![py_format(
        CHATRAG_TEMPLATE,
        &[("context", &context), ("question", first)],
    )?];
    turns.extend(questions.into_iter().skip(1));
    Ok(turns)
}

/// `_generate_coser_prompt`: pick a major character with a fresh
/// `default_rng(12347)` (upstream constructs it inside the function, so every
/// row draws the first sample of the same seed), then format the template.
fn coser_prompt(row: &Value) -> Result<Vec<String>, DatasetError> {
    let majors = field_str_array(row, "major_characters")?;
    if majors.is_empty() {
        // NumPy's `choice` on an empty sequence raises ValueError.
        return Err(DatasetError::Validation(
            "ValueError: a must be greater than 0 unless no samples are taken".to_string(),
        ));
    }
    let mut rng = NumpyGenerator::from_seed(12347);
    let character = &majors[rng.integers(0, majors.len() as i64) as usize];
    let profiles = field_object(row, "character_profiles")?;
    let character_profile_value = profiles
        .get(character)
        .ok_or_else(|| key_error(character))?;
    let character_profile = value_str(character_profile_value);
    let scenario = field_str(row, "scenario")?;
    let book_name = field_str(row, "book")?;
    let key_characters = field_array(row, "key_characters")?;
    let mut motivation = None;
    for key_character in key_characters {
        // Upstream indexes `key_character["name"]` on every element, so a
        // missing key raises KeyError before the default applies.
        if field_str(key_character, "name")? == *character {
            motivation = Some(field_str(key_character, "motivation")?);
            break;
        }
    }
    let motivation = motivation.unwrap_or_else(|| "No motivation provided".to_string());
    let mut others: Vec<String> = Vec::new();
    for (name, profile) in profiles {
        if name == character || profile.is_null() {
            continue;
        }
        others.push(format!("{name}: {}", value_str(profile)));
    }
    Ok(vec![py_format(
        COSER_TEMPLATE,
        &[
            ("character", character),
            ("character_profile", &character_profile),
            ("book_name", &book_name),
            ("scenario", &scenario),
            ("other_character_profiles_str", &others.join("\n\n")),
            ("motivation", &motivation),
        ],
    )?])
}

/// `_generate_mmlu_pro_prompt`: header plus one lettered block per question.
fn mmlu_pro_prompt(rows: &[Value], subject: &str) -> Result<Vec<String>, DatasetError> {
    fn block(row: &Value) -> Result<String, DatasetError> {
        let options = field_str_array(row, "options")?;
        let mut options_str = String::new();
        for (index, option) in options.iter().enumerate() {
            if index > 0 {
                options_str.push('\n');
            }
            let letter = char::from_u32(u32::from(b'A') + index as u32)
                .unwrap_or(char::REPLACEMENT_CHARACTER);
            let _ = write!(options_str, "({letter}) {option}");
        }
        let question = field_str(row, "question")?;
        Ok(format!(
            "Question: {question}\n\nOptions: {options_str}\n\n"
        ))
    }

    let first = rows.first().ok_or_else(|| {
        DatasetError::Validation("IndexError: list index out of range".to_string())
    })?;
    let mut turns = vec![format!(
        "{}{}",
        py_format(MMLU_HEADER, &[("subject", subject)])?,
        block(first)?
    )];
    for row in &rows[1..] {
        turns.push(block(row)?);
    }
    Ok(turns)
}

/// `_generate_hle_prompt`: concatenate the category header, the explicit demo
/// stream truncated to `context_tokens`, and the target question suffix.
fn hle_prompt(
    tokenizer: &TiktokenTokenizer,
    example: &Value,
    demonstrations: &[Value],
    context_tokens: usize,
) -> Result<String, DatasetError> {
    let category = field_str(example, "category")?;
    let question = field_str(example, "question")?;
    let header = format!("{HLE_HEADER_PREFIX}{category}:\n\n");
    let mut prompt_tokens = tokenizer.encode(&header)?;
    let suffix = tokenizer.encode(&format!("\n\nQuestion: {question}\n\nAnswer: "))?;
    let mut context = Vec::new();
    for demo in demonstrations {
        let question = field_str(demo, "question")?;
        let rationale = field_str(demo, "rationale")?;
        context
            .extend(tokenizer.encode(&format!("Question: {question}\n\nAnswer: {rationale}\n\n"))?);
    }
    if context_tokens == 0 || context_tokens > context.len() {
        return Err(DatasetError::Validation(
            "Invalid HLE demonstration-token cutoff".to_string(),
        ));
    }
    prompt_tokens.extend_from_slice(&context[..context_tokens]);
    prompt_tokens.extend_from_slice(&suffix);
    Ok(tokenizer.decode_lossy(&prompt_tokens)?)
}

/// `_generate_stackselect_prompt`: render the v1.1 explicit answer list in
/// order. Answer selection and shuffling are already fixed by `src_id`.
fn stackselect_prompt(question: &str, answers: &[String]) -> String {
    let mut prompt = format!("{STACKSELECT_HEADER}{question}{STACKSELECT_ANSWERS_INTRO}");
    for (i, text) in answers.iter().enumerate() {
        let _ = write!(prompt, "A{}:\n\n{text}\n\n", i + 1);
    }
    prompt.push_str(STACKSELECT_END_PROMPT);
    prompt
}

/// `_generate_textsort_prompt`: replace the original instruction block once.
fn textsort_prompt(prompt: &str) -> String {
    prompt.replacen(TEXTSORT_ORIGINAL_INSTRUCTION, TEXTSORT_NEW_INSTRUCTION, 1)
}

/// `_trim_textsort_prompt`: fit a 100K TextSort prompt by removing tokens from
/// the middle of `chapters[3]`, never by padding a short prompt.
fn trim_textsort_prompt(
    tokenizer: &TiktokenTokenizer,
    prompt: &str,
    part_four: &str,
    num_tokens: usize,
) -> Result<String, DatasetError> {
    const MARKER: &str = "\n\n[... middle of Part 4 omitted to fit the 100K prompt ...]\n\n";

    let target = num_tokens as i64;
    let length = tokenizer.encode(prompt)?.len() as i64;
    if target - 1 <= length && length <= target {
        return Ok(prompt.to_string());
    }
    let tokens = tokenizer.encode(part_four)?;
    let start = prompt.find(part_four).ok_or_else(|| {
        DatasetError::Validation("TextSort Part 4 is absent from the prompt".to_string())
    })?;
    let maximum = tokens.len() as i64 - 200;
    if length < target || maximum <= 0 {
        return Err(DatasetError::Validation(
            "TextSort Part 4 cannot be trimmed to the target length".to_string(),
        ));
    }
    let marker_tokens = tokenizer.encode(MARKER)?.len() as i64;
    let candidate = |remove_count: i64| -> Result<(String, i64), DatasetError> {
        let remaining = tokens.len() as i64 - remove_count;
        let left = remaining / 2;
        let right = remaining - left;
        let mut result = String::with_capacity(prompt.len() + MARKER.len());
        result.push_str(&prompt[..start]);
        result.push_str(&tokenizer.decode_lossy(&tokens[..left as usize])?);
        result.push_str(MARKER);
        result
            .push_str(&tokenizer.decode_lossy(&tokens[(tokens.len() as i64 - right) as usize..])?);
        result.push_str(&prompt[start + part_four.len()..]);
        let length = tokenizer.encode(&result)?.len() as i64;
        Ok((result, length))
    };
    let better = |length: i64, best: &Option<(String, i64)>| {
        best.as_ref().is_none_or(|(_, best_length)| {
            ((length - target).abs(), length) < ((best_length - target).abs(), *best_length)
        })
    };

    let mut remove_count = maximum.min(length - target + marker_tokens);
    let mut tried = HashSet::new();
    let mut best: Option<(String, i64)> = None;
    for _ in 0..12 {
        remove_count = remove_count.clamp(1, maximum);
        if !tried.insert(remove_count) {
            break;
        }
        let (result, candidate_length) = candidate(remove_count)?;
        if candidate_length == target {
            return Ok(result);
        }
        if better(candidate_length, &best) {
            best = Some((result, candidate_length));
        }
        remove_count += candidate_length - target;
    }
    let center = remove_count.clamp(1, maximum);
    for radius in [8_i64, 32, 128] {
        let lower = 1.max(center - radius);
        let upper = maximum.min(center + radius);
        for remove_count in lower..=upper {
            if !tried.insert(remove_count) {
                continue;
            }
            let (result, candidate_length) = candidate(remove_count)?;
            if candidate_length == target {
                return Ok(result);
            }
            if better(candidate_length, &best) {
                best = Some((result, candidate_length));
            }
        }
    }
    if let Some((result, length)) = best
        && length == target - 1
    {
        return Ok(result);
    }
    Err(DatasetError::Validation(
        "Could not fit TextSort Part 4 to the target length".to_string(),
    ))
}

/// `_pad_or_truncate_prompt`: fit `prompt` to exactly `num_tokens` o200k_base
/// tokens by truncating or by repeating the padding text and truncating the
/// re-encoded padding.
fn pad_or_truncate_prompt(
    tokenizer: &TiktokenTokenizer,
    prompt: &str,
    num_tokens: usize,
) -> Result<String, DatasetError> {
    let tokens = tokenizer.encode(prompt)?;
    if tokens.len() > num_tokens {
        return Ok(tokenizer.decode_lossy(&tokens[..num_tokens])?);
    }
    if tokens.len() < num_tokens {
        let padding_tokens = tokenizer.encode(PADDING_TEXT)?;
        let tokens_needed = num_tokens - tokens.len();
        let repeats = tokens_needed.div_ceil(padding_tokens.len());
        let padded = format!("{}{}", prompt, PADDING_TEXT.repeat(repeats));
        let padded_tokens = tokenizer.encode(&padded)?;
        return Ok(tokenizer.decode_lossy(&padded_tokens[..num_tokens])?);
    }
    Ok(prompt.to_string())
}

// ---------------------------------------------------------------------------
// CPython/pandas emulation helpers: errors are phrased like the upstream
// exception so a failure reads the same in either implementation.
// ---------------------------------------------------------------------------

/// `KeyError: 'name'` as raised by a mapping or DataFrame column lookup.
fn key_error(name: &str) -> DatasetError {
    DatasetError::Validation(format!("KeyError: {}", python_repr_str(name)))
}

/// `TypeError` from a subscript or unpack against the wrong type.
fn type_error(container: &str, expected: &str) -> DatasetError {
    DatasetError::Validation(format!(
        "TypeError: {container} value does not hold the expected {expected}"
    ))
}

/// CPython's name for a JSON value's type, for error messages.
fn py_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// `row[name]`, with pandas/dict-flavored errors.
fn field<'a>(row: &'a Value, name: &str) -> Result<&'a Value, DatasetError> {
    match row {
        Value::Object(map) => map.get(name).ok_or_else(|| key_error(name)),
        other => Err(DatasetError::Validation(format!(
            "TypeError: '{}' object is not subscriptable",
            py_type_name(other)
        ))),
    }
}

/// `row[name]` as a string.
fn field_str(row: &Value, name: &str) -> Result<String, DatasetError> {
    match field(row, name)? {
        Value::String(text) => Ok(text.clone()),
        other => Err(type_error(py_type_name(other), "str")),
    }
}

/// `row[name]` as an array.
fn field_array<'a>(row: &'a Value, name: &str) -> Result<&'a [Value], DatasetError> {
    match field(row, name)? {
        Value::Array(items) => Ok(items),
        other => Err(type_error(py_type_name(other), "list")),
    }
}

/// `row[name]` as an object.
fn field_object<'a>(row: &'a Value, name: &str) -> Result<&'a Map<String, Value>, DatasetError> {
    match field(row, name)? {
        Value::Object(map) => Ok(map),
        other => Err(type_error(py_type_name(other), "dict")),
    }
}

/// `row[name]` as a vector of strings.
fn field_str_array(row: &Value, name: &str) -> Result<Vec<String>, DatasetError> {
    field_array(row, name)?
        .iter()
        .map(|value| match value {
            Value::String(text) => Ok(text.clone()),
            other => Err(type_error(py_type_name(other), "str")),
        })
        .collect()
}

/// The row's `turns` list as strings.
fn turns_of(row: &Value) -> Result<Vec<String>, DatasetError> {
    field_str_array(row, "turns")
}

/// Replace the row's `turns` in place, preserving column order.
fn set_turns(row: &mut Value, turns: Vec<String>) {
    if let Value::Object(map) = row {
        map.insert(
            "turns".to_string(),
            Value::Array(turns.into_iter().map(Value::String).collect()),
        );
    }
}

/// Parse v1.1's `mmlu_pro_(group, 'category')` source reference.
fn parse_mmlu_pro_src_id(src_id: &str) -> Result<(usize, String), DatasetError> {
    let invalid = || {
        DatasetError::Validation(format!(
            "ValueError: invalid MMLU-Pro src_id: {}",
            python_repr_str(src_id)
        ))
    };
    let tuple = src_id
        .strip_prefix("mmlu_pro_(")
        .and_then(|rest| rest.strip_suffix(')'))
        .ok_or_else(invalid)?;
    let (group, category) = tuple.split_once(',').ok_or_else(invalid)?;
    let group = usize::try_from(parse_python_int(group)?).map_err(|_| invalid())?;
    Ok((group, parse_python_quoted_string(category.trim())?))
}

/// Decode the quoted string shape used by the pinned MMLU source references.
/// Unknown escapes retain their backslash, matching Python string literals.
fn parse_python_quoted_string(text: &str) -> Result<String, DatasetError> {
    let invalid = || {
        DatasetError::Validation(format!(
            "ValueError: expected a quoted Python string: {}",
            python_repr_str(text)
        ))
    };
    let quote = text.chars().next().ok_or_else(invalid)?;
    if !matches!(quote, '\'' | '"') || text.len() < 2 || !text.ends_with(quote) {
        return Err(invalid());
    }
    let inner = &text[quote.len_utf8()..text.len() - quote.len_utf8()];
    let mut decoded = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(character) = chars.next() {
        if character != '\\' {
            decoded.push(character);
            continue;
        }
        let escaped = chars.next().ok_or_else(invalid)?;
        match escaped {
            'n' => decoded.push('\n'),
            'r' => decoded.push('\r'),
            't' => decoded.push('\t'),
            '\\' => decoded.push('\\'),
            '\'' => decoded.push('\''),
            '"' => decoded.push('"'),
            other => {
                decoded.push('\\');
                decoded.push(other);
            }
        }
    }
    Ok(decoded)
}

/// `int(text)` with CPython's error text.
fn parse_python_int(text: &str) -> Result<i64, DatasetError> {
    text.trim().parse::<i64>().map_err(|_| {
        DatasetError::Validation(format!(
            "ValueError: invalid literal for int() with base 10: {}",
            python_repr_str(text)
        ))
    })
}

/// pandas/NumPy positional indexing: negative indices wrap, and an
/// out-of-range index raises `IndexError: index {i} is out of bounds for axis
/// 0 with size {len}`.
fn py_index<T>(items: &[T], index: i64) -> Result<&T, DatasetError> {
    let len = items.len() as i64;
    let wrapped = if index < 0 { index + len } else { index };
    if wrapped < 0 || wrapped >= len {
        return Err(DatasetError::Validation(format!(
            "IndexError: index {index} is out of bounds for axis 0 with size {len}"
        )));
    }
    Ok(&items[wrapped as usize])
}

/// Every `_N` group in order, mirroring `re.findall(r"_(\d+)", ...)`.
fn underscore_ints(text: &str) -> Vec<i64> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'_' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if let Ok(value) = text[i + 1..j].parse::<i64>() {
                out.push(value);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// Upstream's external-dataset cache key, `f"{dataset}_{config_name}"`.
fn external_key(dataset: &str, config_name: &str) -> String {
    format!("{dataset}_{config_name}")
}

/// Borrow a loaded dataset's row vector, rejecting an entry with another shape.
fn external_rows<'a>(
    external: &'a HashMap<String, ExternalData>,
    key: &str,
) -> Result<&'a [Value], DatasetError> {
    match external.get(key) {
        Some(ExternalData::Rows(rows)) => Ok(rows),
        _ => Err(DatasetError::Validation(format!(
            "external dataset {key} is not loaded as rows"
        ))),
    }
}

/// pandas `df[df[field] == key]` string rendering: string fields compare as
/// text and integer fields compare as their decimal text (LiveCodeBench's
/// `question_id` is numeric while the src_id is text). `None` for a row whose
/// field can never match the filter.
fn rendered_field(row: &Value, name: &str) -> Option<String> {
    match row.get(name) {
        Some(Value::String(text)) => Some(text.clone()),
        Some(Value::Number(number)) => Some(number.to_string()),
        _ => None,
    }
}

/// First matching row position per rendered field value.
///
/// `find_row` runs once per placeholder row over the whole external dataset,
/// so scanning per call costs O(placeholder rows x external rows) at load.
/// Building this once per `(dataset, field)` makes each lookup O(1) instead.
fn first_match_index(rows: &[Value], field: &str) -> HashMap<String, usize> {
    let mut index = HashMap::with_capacity(rows.len());
    for (position, row) in rows.iter().enumerate() {
        if let Some(rendered) = rendered_field(row, field) {
            // `.iloc[0]`: the earliest matching row wins.
            index.entry(rendered).or_insert(position);
        }
    }
    index
}

/// `.iloc[0]` of the filtered frame through a prebuilt first-match index: the
/// first matching row, or the out-of-bounds error pandas raises on an empty
/// selection.
fn find_row(
    rows: &[Value],
    index: &HashMap<String, usize>,
    key: &str,
) -> Result<Value, DatasetError> {
    let position = index.get(key).copied().ok_or_else(|| {
        DatasetError::Validation(
            "IndexError: single positional indexer is out-of-bounds".to_string(),
        )
    })?;
    Ok(rows[position].clone())
}

/// `dataset.select(ids)`: positional selection preserving order and
/// duplicates, like HF `datasets`.
fn select_rows(rows: &[Value], ids: &[i64]) -> Result<Vec<Value>, DatasetError> {
    ids.iter().map(|&id| py_index(rows, id).cloned()).collect()
}

/// `_get_num_tokens_from_config`: the first `throughput_Nk` group times 1000.
fn num_tokens_from_config(config: &str) -> Result<usize, DatasetError> {
    const NEEDLE: &str = "throughput_";
    let mut offset = 0;
    while let Some(relative) = config[offset..].find(NEEDLE) {
        let start = offset + relative + NEEDLE.len();
        let digits: String = config[start..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        if !digits.is_empty() && config[start + digits.len()..].starts_with('k') {
            let value = digits.parse::<usize>().map_err(|_| {
                DatasetError::Validation(format!(
                    "ValueError: Could not determine num_tokens from speed_config: {config}"
                ))
            })?;
            return Ok(value * 1000);
        }
        offset = start;
    }
    Err(DatasetError::Validation(format!(
        "ValueError: Could not determine num_tokens from speed_config: {config}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    use crate::dataset::fetch::HttpDatasetFetcher;

    fn capture_fetch_url_timing() -> (Vec<Value>, String) {
        let fetcher = Arc::new(LcbStubFetcher {
            calls: std::sync::Mutex::new(Vec::new()),
            fail: &[],
        });
        let preparer = Preparer::new("qualitative", fetcher, None, AcquisitionPolicy::default());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        aiperf_test_support::tracing_capture::capture_logs(|| {
            runtime
                .block_on(preparer.fetch_url_rows(LCB_URLS[0]))
                .unwrap()
        })
    }

    #[test]
    fn speedbench_timing_enabled_emits_the_fetch_url_step_and_is_cached() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::speedbench_timing_enabled_emits_the_fetch_url_step_and_is_cached"
            ),
            &[(SPEEDBENCH_TIMING_ENV, Some("YeS"))],
        ) {
            return;
        }
        assert!(speedbench_timing_enabled());
        let (rows, logs) = capture_fetch_url_timing();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            logs.lines()
                .filter(|line| line.contains("speedbench resolve sub-phase"))
                .count(),
            1,
            "{logs}"
        );
        assert!(logs.contains("step=\"fetch_url\""), "{logs}");
        assert!(logs.contains(LCB_URLS[0]), "{logs}");
        assert!(logs.contains("bytes 1 rows"), "{logs}");
        // SAFETY: this test runs alone in a dedicated child process.
        unsafe { std::env::set_var(SPEEDBENCH_TIMING_ENV, "false") };
        assert!(speedbench_timing_enabled(), "first read must remain cached");
    }

    fn assert_speedbench_timing_disabled(test: &str, value: Option<&str>) {
        if aiperf_test_support::isolation::ran_in_child(test, &[(SPEEDBENCH_TIMING_ENV, value)]) {
            return;
        }
        assert!(!speedbench_timing_enabled());
        let (rows, logs) = capture_fetch_url_timing();
        assert_eq!(rows.len(), 1);
        assert!(!logs.contains("speedbench resolve sub-phase"), "{logs}");
        SpeedbenchTimer::start().step("disabled", || panic!("disabled detail must not run"));
    }

    #[test]
    fn speedbench_timing_unset_is_disabled() {
        assert_speedbench_timing_disabled(
            concat!(module_path!(), "::speedbench_timing_unset_is_disabled"),
            None,
        );
    }

    #[test]
    fn speedbench_timing_false_is_disabled() {
        assert_speedbench_timing_disabled(
            concat!(module_path!(), "::speedbench_timing_false_is_disabled"),
            Some("off"),
        );
    }

    #[test]
    fn speedbench_timing_malformed_is_disabled() {
        assert_speedbench_timing_disabled(
            concat!(module_path!(), "::speedbench_timing_malformed_is_disabled"),
            Some(" true "),
        );
    }

    #[derive(Default)]
    struct RetryClock {
        delays: std::cell::RefCell<Vec<i64>>,
    }

    fn immediate_sleep(clock: &Rc<RetryClock>) -> impl FnMut(i64) -> std::future::Ready<()> {
        let clock = Rc::clone(clock);
        move |duration_ns| {
            clock.delays.borrow_mut().push(duration_ns);
            std::future::ready(())
        }
    }

    fn download_error(error_type: &str) -> DatasetError {
        DatasetError::Download(crate::dataset::error::DownloadError {
            code: None,
            error_type: error_type.to_string(),
            connection_failed: false,
            message: error_type.to_string(),
            cause: None,
            context: None,
        })
    }

    #[tokio::test]
    async fn source_load_retries_only_timeouts_with_v11_backoff() {
        let clock = Rc::new(RetryClock::default());
        let mut attempts = 0;
        let data = load_external_with_retries(
            "cais/hle",
            "test",
            || {
                attempts += 1;
                std::future::ready(if attempts < 3 {
                    Err(DatasetError::Validation("failed: TimeoutError".to_string()))
                } else {
                    Ok(ExternalData::Rows(Vec::new()))
                })
            },
            immediate_sleep(&clock),
        )
        .await
        .expect("third attempt succeeds");
        assert!(matches!(data, ExternalData::Rows(rows) if rows.is_empty()));
        assert_eq!(attempts, 3);
        assert_eq!(*clock.delays.borrow(), [5_000_000_000, 10_000_000_000]);

        let clock = Rc::new(RetryClock::default());
        let mut attempts = 0;
        let error = load_external_with_retries(
            "cais/hle",
            "test",
            || {
                attempts += 1;
                std::future::ready(Err(DatasetError::HttpStatus {
                    status: 429,
                    message: "rate limited".to_string(),
                    error_code: None,
                    error_type: "rate limited".to_string(),
                    public_message: None,
                }))
            },
            immediate_sleep(&clock),
        )
        .await
        .expect_err("non-timeout failure is terminal");
        assert!(matches!(
            error,
            DatasetError::HttpStatus { status: 429, .. }
        ));
        assert_eq!(attempts, 1);
        assert!(clock.delays.borrow().is_empty());

        let clock = Rc::new(RetryClock::default());
        let mut attempts = 0;
        let error = load_external_with_retries(
            "cais/hle",
            "test",
            || {
                attempts += 1;
                std::future::ready(Err(DatasetError::Validation(
                    "failed: TimeoutError".to_string(),
                )))
            },
            immediate_sleep(&clock),
        )
        .await
        .expect_err("third timeout is terminal");
        assert!(error.to_string().contains("TimeoutError"));
        assert_eq!(attempts, 3);
        assert_eq!(*clock.delays.borrow(), [5_000_000_000, 10_000_000_000]);
    }

    #[tokio::test]
    async fn source_load_retries_download_timeouts_with_v11_backoff() {
        let clock = Rc::new(RetryClock::default());
        let mut attempts = 0;
        let data = load_external_with_retries(
            "AdaLEval/textsort",
            "test",
            || {
                attempts += 1;
                std::future::ready(if attempts < 3 {
                    Err(download_error("TimeoutError"))
                } else {
                    Ok(ExternalData::Rows(Vec::new()))
                })
            },
            immediate_sleep(&clock),
        )
        .await
        .expect("third attempt succeeds after structured download timeouts");
        assert!(matches!(data, ExternalData::Rows(rows) if rows.is_empty()));
        assert_eq!(attempts, 3);
        assert_eq!(*clock.delays.borrow(), [5_000_000_000, 10_000_000_000]);

        let clock = Rc::new(RetryClock::default());
        let mut attempts = 0;
        let error = load_external_with_retries(
            "AdaLEval/textsort",
            "test",
            || {
                attempts += 1;
                std::future::ready(Err(download_error("ProtocolError")))
            },
            immediate_sleep(&clock),
        )
        .await
        .expect_err("structured non-timeout download failure is terminal");
        assert!(matches!(error, DatasetError::Download(_)));
        assert_eq!(attempts, 1);
        assert!(clock.delays.borrow().is_empty());
    }

    /// A direct source's config name is its URL. Every timeout attempt logs
    /// it (two retry warnings, then the final error), and none of those
    /// records may carry authored userinfo or a sensitive query parameter.
    #[test]
    fn source_load_timeout_logs_redact_a_url_config_name() {
        const URL: &str = "https://reader:hunter2@raw.githubusercontent.com/org/repo/main/data.jsonl?token=qsecret";
        let clock = Rc::new(RetryClock::default());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (attempts, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            let mut attempts = 0;
            let error = runtime
                .block_on(load_external_with_retries(
                    source_names::MTBENCH,
                    URL,
                    || {
                        attempts += 1;
                        std::future::ready(Err(download_error("TimeoutError")))
                    },
                    immediate_sleep(&clock),
                ))
                .expect_err("three timeouts are terminal");
            assert!(matches!(error, DatasetError::Download(_)));
            attempts
        });
        assert_eq!(attempts, 3);
        assert_eq!(*clock.delays.borrow(), [5_000_000_000, 10_000_000_000]);
        assert_eq!(
            logs.matches("SPEED-Bench source download timed out; retrying")
                .count(),
            2,
            "{logs}"
        );
        assert_eq!(
            logs.matches("SPEED-Bench source download timed out after all attempts")
                .count(),
            1,
            "{logs}"
        );
        assert!(
            logs.contains("raw.githubusercontent.com/org/repo/main/data.jsonl"),
            "the redacted source must still be named: {logs}"
        );
        for secret in ["hunter2", "reader:", "qsecret"] {
            assert!(
                !logs.contains(secret),
                "timeout logs leaked {secret:?}: {logs}"
            );
        }
    }

    // -- Template pins: byte length plus blake3 digest against the upstream
    // literals, so an accidental edit fails here before any manifest can.

    fn digest(text: &str) -> String {
        blake3::hash(text.as_bytes()).to_hex().to_string()
    }

    #[test]
    fn template_digests_match_upstream() {
        let cases: [(&str, &str, usize, &str); 10] = [
            (
                "STACKSELECT_HEADER",
                STACKSELECT_HEADER,
                1400,
                "415ae4960cfc9fe3f9b7aa70c347372cbac048e75501b7b786f6b7117fd0090a",
            ),
            (
                "STACKSELECT_ANSWERS_INTRO",
                STACKSELECT_ANSWERS_INTRO,
                36,
                "c09046c1963b5ba6f57138008ba807aee5f8525ed5693d7eda2908868214057e",
            ),
            (
                "STACKSELECT_END_PROMPT",
                STACKSELECT_END_PROMPT,
                285,
                "dd39c9717cb4576741b4788d5395e600b9a77b9e335c54414f8809f65878cbc8",
            ),
            (
                "TEXTSORT_ORIGINAL_INSTRUCTION",
                TEXTSORT_ORIGINAL_INSTRUCTION,
                1047,
                "9f2879a5180429c87acf5c5f3f12124e2ea423486a224e27f76dd407055c2946",
            ),
            (
                "TEXTSORT_NEW_INSTRUCTION",
                TEXTSORT_NEW_INSTRUCTION,
                1290,
                "6790cba6605ac9c9e164c8554f180c839e6e357748356c269ffd7579d8511308",
            ),
            (
                "WRITING_TEMPLATE",
                WRITING_TEMPLATE,
                607,
                "5c46ef34dabd64a5e9f057c43f9a10635f942fd2748ee0e273cad46ef19012cc",
            ),
            (
                "CHATRAG_TEMPLATE",
                CHATRAG_TEMPLATE,
                100,
                "5fe6a95b29fc4ac45e67c2cf1abd7150f09729cb24dcbde335356f1ae09af3f0",
            ),
            (
                "COSER_TEMPLATE",
                COSER_TEMPLATE,
                547,
                "29d1ecc093cd6c30ef71ef7edd312b4fd84a962eb7480a7fb75238e800db961b",
            ),
            (
                "MMLU_HEADER",
                MMLU_HEADER,
                187,
                "e41dc274c9d4183b996bd9378213f21ade59a473f9927463de6a9f2a888784b5",
            ),
            (
                "PADDING_TEXT",
                PADDING_TEXT,
                19,
                "6f518b6c8af23fa2c7ea8c22cd5acc965b15575ca948537d09a00a506a18b483",
            ),
        ];
        for (name, text, length, expected) in cases {
            assert_eq!(text.len(), length, "{name} byte length");
            assert_eq!(digest(text), expected, "{name} digest");
        }
        assert_eq!(TURNS_PLACEHOLDER.len(), 73);
        assert_eq!(
            digest(TURNS_PLACEHOLDER),
            "516d37450528d9091eb59f9ecc1ca9896eea7579f8aa62e5afd03f26cbe0ab5e"
        );
    }

    // -- RNG shadow vectors: precomputed NumPy/CPython draws that pin the
    // exact sequences the generators consume.

    #[test]
    fn coser_rng_matches_fresh_default_rng() {
        // np.random.default_rng(12347).integers(0, k) on a FRESH generator:
        // upstream builds the RNG inside the per-row function.
        let expected = [(3, 1), (5, 3), (7, 4), (11, 6)];
        for (k, want) in expected {
            let mut rng = NumpyGenerator::from_seed(12347);
            assert_eq!(rng.integers(0, k), want, "integers(0, {k})");
        }
    }

    // -- Parsing helpers.

    #[test]
    fn num_tokens_from_config_scans_like_regex() {
        assert_eq!(
            num_tokens_from_config("throughput_1k").expect("tokens"),
            1000
        );
        assert_eq!(
            num_tokens_from_config("throughput_32k").expect("tokens"),
            32000
        );
        assert_eq!(
            num_tokens_from_config("throughput_100k").expect("tokens"),
            100000
        );
        // re.search finds the pattern anywhere in the string.
        assert_eq!(
            num_tokens_from_config("athroughput_2k").expect("tokens"),
            2000
        );
        assert_eq!(
            num_tokens_from_config("throughput_k throughput_4k").expect("tokens"),
            4000
        );
        let error = num_tokens_from_config("qualitative")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Could not determine num_tokens from speed_config: qualitative"),
            "{error}"
        );
    }

    #[test]
    fn underscore_ints_matches_re_findall() {
        assert_eq!(underscore_ints("bamboo_12_4096_3"), [12, 4096, 3]);
        assert_eq!(underscore_ints("no_ids_here"), Vec::<i64>::new());
        assert_eq!(underscore_ints("role_general_0_1_2"), [0, 1, 2]);
        // A trailing underscore without digits is not a group.
        assert_eq!(underscore_ints("x_1_"), [1]);
    }

    #[test]
    fn parse_python_int_matches_cpython() {
        assert_eq!(parse_python_int("42").expect("int"), 42);
        assert_eq!(parse_python_int("  -7 ").expect("int"), -7);
        let error = parse_python_int("abc").unwrap_err().to_string();
        assert!(
            error.contains("invalid literal for int() with base 10: 'abc'"),
            "{error}"
        );
    }

    #[test]
    fn py_index_wraps_like_pandas() {
        let items = ["a", "b", "c"];
        assert_eq!(*py_index(&items, 0).expect("index"), "a");
        assert_eq!(*py_index(&items, -1).expect("index"), "c");
        let error = py_index(&items, 3).unwrap_err().to_string();
        assert!(
            error.contains("index 3 is out of bounds for axis 0 with size 3"),
            "{error}"
        );
        let error = py_index(&items, -4).unwrap_err().to_string();
        assert!(error.contains("index -4 is out of bounds"), "{error}");
    }

    #[test]
    fn field_matching_accepts_numeric_question_ids() {
        // LiveCodeBench's `question_id` is numeric; the row src_id is text.
        let row = serde_json::json!({"question_id": 445, "question_content": "q"});
        assert_eq!(rendered_field(&row, "question_id").as_deref(), Some("445"));
        assert_eq!(
            rendered_field(&row, "question_content").as_deref(),
            Some("q")
        );
        assert_eq!(rendered_field(&row, "absent"), None);
        let rows = [row];
        let index = first_match_index(&rows, "question_id");
        assert_eq!(
            find_row(&rows, &index, "445").expect("row")["question_content"],
            "q"
        );
        let error = find_row(&rows, &index, "446").unwrap_err().to_string();
        assert!(
            error.contains("single positional indexer is out-of-bounds"),
            "{error}"
        );
        let empty: Vec<Value> = Vec::new();
        let error = find_row(&empty, &first_match_index(&empty, "question_id"), "445")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("single positional indexer is out-of-bounds"),
            "{error}"
        );
    }

    /// `.iloc[0]` keeps the *first* matching row. The memoized index must
    /// preserve that for duplicate keys rather than letting a later row win.
    #[test]
    fn row_index_keeps_the_first_matching_row() {
        let rows = [
            serde_json::json!({"id": "dup", "article": "first"}),
            serde_json::json!({"id": "dup", "article": "second"}),
            serde_json::json!({"id": "other", "article": "third"}),
        ];
        let index = first_match_index(&rows, "id");
        assert_eq!(
            find_row(&rows, &index, "dup").expect("row")["article"],
            "first"
        );
        assert_eq!(
            find_row(&rows, &index, "other").expect("row")["article"],
            "third"
        );
    }

    #[test]
    fn field_access_reports_python_style_errors() {
        let row = serde_json::json!({"present": "value"});
        let error = field(&row, "absent").unwrap_err().to_string();
        assert!(error.contains("KeyError: 'absent'"), "{error}");
        let error = field(&serde_json::json!(["a"]), "x")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("'list' object is not subscriptable"),
            "{error}"
        );
        let error = field_str(&serde_json::json!({"n": 3}), "n")
            .unwrap_err()
            .to_string();
        assert!(error.contains("int"), "{error}");
    }

    // -- Token fitting.

    #[test]
    fn pad_or_truncate_hits_exact_token_counts() {
        let tokenizer = TiktokenTokenizer::builtin();
        let prompt = "The quick brown fox jumps over the lazy dog. ".repeat(40);
        let target = 256;
        let padded = pad_or_truncate_prompt(&tokenizer, &prompt, target).expect("pad");
        assert_eq!(tokenizer.encode(&padded).expect("encode").len(), target);
        // The original text survives semantically: the padding text was
        // appended after it (re-encoding can merge tokens across the seam,
        // so byte-prefix equality is not guaranteed).
        assert!(padded.contains("quick brown fox"), "{padded:?}");

        let long = "word ".repeat(2000);
        let truncated = pad_or_truncate_prompt(&tokenizer, &long, 128).expect("truncate");
        assert_eq!(tokenizer.encode(&truncated).expect("encode").len(), 128);

        let exact = "hello world";
        let n = tokenizer.encode(exact).expect("encode").len();
        assert_eq!(
            pad_or_truncate_prompt(&tokenizer, exact, n).expect("exact"),
            exact
        );
    }

    // -- Generators.

    #[test]
    fn writing_prompt_joins_contents() {
        let prompt = writing_prompt(&["alpha".to_string(), "beta".to_string()]).expect("prompt");
        assert!(
            prompt.starts_with("\nI want you to act as a long dialogue completer.\n"),
            "{prompt:?}"
        );
        assert!(
            prompt.contains(
                "START CONTENT 1\n\nalpha\n\nEND CONTENT\n\nSTART CONTENT 2\n\nbeta\n\nEND CONTENT"
            ),
            "{prompt:?}"
        );
        assert!(prompt.ends_with("END CONTENT\n"), "{prompt:?}");
    }

    #[test]
    fn textsort_prompt_replaces_the_instruction_once() {
        let prompt = format!("{TEXTSORT_ORIGINAL_INSTRUCTION}PARTS HERE");
        let replaced = textsort_prompt(&prompt);
        assert!(
            replaced.starts_with(TEXTSORT_NEW_INSTRUCTION),
            "{replaced:?}"
        );
        assert!(replaced.ends_with("PARTS HERE"), "{replaced:?}");
        assert_eq!(
            replaced.len() + TEXTSORT_ORIGINAL_INSTRUCTION.len(),
            prompt.len() + TEXTSORT_NEW_INSTRUCTION.len()
        );
        // No occurrence: unchanged.
        assert_eq!(textsort_prompt("nothing to replace"), "nothing to replace");
    }

    #[test]
    fn stackselect_prompt_preserves_the_explicit_answer_order() {
        let question = "Which database fits?";
        let answers: Vec<String> = (1..=3)
            .map(|i| format!("Answer option {i} text."))
            .collect();
        let prompt = stackselect_prompt(question, &answers);
        assert!(prompt.starts_with(STACKSELECT_HEADER), "{prompt:?}");
        assert!(
            prompt.contains(&format!(
                "{question}\n\nPossible answers are given below.\n\
                 A1:\n\nAnswer option 1 text.\n\n\
                 A2:\n\nAnswer option 2 text.\n\n\
                 A3:\n\nAnswer option 3 text.\n\n"
            )),
            "{prompt:?}"
        );
        assert!(prompt.ends_with(STACKSELECT_END_PROMPT), "{prompt:?}");
    }

    #[test]
    fn mmlu_pro_prompt_letters_options() {
        let rows = vec![
            serde_json::json!({"question": "q1", "options": ["x", "y"]}),
            serde_json::json!({"question": "q2", "options": ["p", "q", "r"]}),
        ];
        let turns = mmlu_pro_prompt(&rows, "physics").expect("turns");
        assert_eq!(turns.len(), 2);
        assert!(
            turns[0].starts_with(
                "The following are multiple choice questions (with answers) about physics."
            ),
            "{:?}",
            turns[0]
        );
        assert!(
            turns[0].ends_with("Question: q1\n\nOptions: (A) x\n(B) y\n\n"),
            "{:?}",
            turns[0]
        );
        assert_eq!(turns[1], "Question: q2\n\nOptions: (A) p\n(B) q\n(C) r\n\n");
    }

    #[test]
    fn chatrag_prompt_splits_first_question() {
        let row = serde_json::json!({
            "ctxs": [{"text": "ctx one"}, {"text": "ctx two"}],
            "messages": [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "an answer"},
                {"role": "user", "content": "second question"},
            ],
        });
        let turns = chatrag_prompt(&row).expect("turns");
        assert_eq!(turns.len(), 2);
        assert_eq!(
            turns[0],
            "Please give a full and complete answer for the questions. \n\nContext:\nctx one\n\nctx two\n\nQuestion:\nfirst question"
        );
        assert_eq!(turns[1], "second question");
    }

    #[test]
    fn coser_prompt_is_deterministic_with_null_profiles() {
        let row = serde_json::json!({
            "major_characters": ["Alice", "Bob", "Carol"],
            "character_profiles": {"Alice": "brave", "Bob": null, "Carol": "quiet"},
            "scenario": "a storm",
            "book": "Example Book",
            "key_characters": [{"name": "Carol", "motivation": "survive"}],
        });
        let first = coser_prompt(&row).expect("prompt");
        let second = coser_prompt(&row).expect("prompt");
        assert_eq!(first, second, "fresh seeded RNG per call is deterministic");
        let text = &first[0];
        // default_rng(12347).integers(0, 3) == 1, so Bob is the character and
        // his null profile renders as "None".
        assert!(
            text.starts_with("You are Bob from Example Book.\n===Bob's Profile===\nNone\n"),
            "{text}"
        );
        assert!(text.contains("===Current Scenario===\na storm\n"), "{text}");
        // Bob is excluded from the others list; Carol (non-null) is present.
        let others = "===Information about the other Characters===\nAlice: brave\n\nCarol: quiet\n";
        assert!(text.contains(others), "{text}");
        // No key_characters entry names Bob, so the default applies.
        assert!(
            text.contains("===Your Inner Thoughts===\nNo motivation provided\n"),
            "{text}"
        );
    }

    #[test]
    fn coser_prompt_propagates_missing_keys() {
        let row = serde_json::json!({
            "major_characters": ["Alice"],
            "character_profiles": {},
            "scenario": "s",
            "book": "b",
            "key_characters": [],
        });
        let error = coser_prompt(&row).unwrap_err().to_string();
        assert!(error.contains("KeyError: 'Alice'"), "{error}");
    }

    #[test]
    fn hle_prompt_uses_the_explicit_demos_and_cutoff() {
        let tokenizer = TiktokenTokenizer::builtin();
        let demos = vec![
            serde_json::json!({"question": "demo one", "rationale": "answer one"}),
            serde_json::json!({"question": "demo two", "rationale": "answer two"}),
        ];
        let example = serde_json::json!({"category": "math", "question": "What is 2+2?"});
        let context_tokens = tokenizer
            .encode("Question: demo one\n\nAnswer: answer one\n\n")
            .expect("encode")
            .len();
        let first = hle_prompt(&tokenizer, &example, &demos, context_tokens).expect("prompt");
        let second = hle_prompt(&tokenizer, &example, &demos, context_tokens).expect("prompt");
        assert_eq!(first, second);
        assert!(
            first.starts_with("Please answer the question below.\n\nHere are some examples"),
            "{first:?}"
        );
        assert!(
            first.contains("Question: demo one\n\nAnswer: answer one"),
            "{first:?}"
        );
        assert!(!first.contains("demo two"), "{first:?}");
        assert!(
            first.ends_with("\n\nQuestion: What is 2+2?\n\nAnswer: "),
            "{first:?}"
        );
    }

    #[test]
    fn hle_prompt_rejects_an_invalid_cutoff() {
        let tokenizer = TiktokenTokenizer::builtin();
        let demos = vec![serde_json::json!({"question": "q", "rationale": "a"})];
        let example = serde_json::json!({"category": "math", "question": "q?"});
        for cutoff in [0, usize::MAX] {
            let error = hle_prompt(&tokenizer, &example, &demos, cutoff)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("Invalid HLE demonstration-token cutoff"),
                "{error}"
            );
        }
    }

    // -- Arm-level resolution against pre-staged external fixtures. The
    // fetcher is never called for pre-staged datasets, so a real
    // HttpDatasetFetcher over a temp dir is inert here.

    fn temp_preparer(config: &str) -> Preparer {
        let dir = std::env::temp_dir().join(format!("speed-bench-prepare-{}", std::process::id()));
        Preparer::new(
            config,
            Arc::new(HttpDatasetFetcher::new(dir)),
            None,
            AcquisitionPolicy::default(),
        )
    }

    fn stage_rows(preparer: &mut Preparer, key: &str, rows: Vec<Value>) {
        preparer
            .external
            .insert(key.to_string(), ExternalData::Rows(rows));
    }

    fn placeholder_row(source: &str, src_id: &str, template: &str) -> Value {
        serde_json::json!({
            "question_id": src_id,
            "src_id": src_id,
            "source": source,
            "category": "cat",
            "turns": [format!("{TURNS_PLACEHOLDER}\n\n{template}")],
        })
    }

    fn turns(value: &Value) -> Vec<String> {
        value["turns"]
            .as_array()
            .expect("turns array")
            .iter()
            .map(|v| v.as_str().expect("turn").to_string())
            .collect()
    }

    #[tokio::test]
    async fn cnn_arm_formats_the_article() {
        let mut preparer = temp_preparer("qualitative");
        stage_rows(
            &mut preparer,
            "abisee/cnn_dailymail_3.0.0",
            vec![serde_json::json!({"id": "cnn_1", "article": "the article body"})],
        );
        let mut row = placeholder_row(
            "abisee/cnn_dailymail",
            "cnn_1",
            "Summarize this:\n\n{article}",
        );
        preparer.resolve_row(&mut row).await.expect("resolve");
        assert_eq!(turns(&row), ["Summarize this:\n\nthe article body"]);
    }

    #[tokio::test]
    async fn lcb_arm_matches_numeric_question_ids() {
        let mut preparer = temp_preparer("qualitative");
        stage_rows(
            &mut preparer,
            "livecodebench/code_generation_lite_test",
            vec![serde_json::json!({
                "question_id": 445,
                "question_content": "write fizzbuzz",
                "starter_code": "def f():",
            })],
        );
        let mut row = placeholder_row(
            "livecodebench/code_generation_lite",
            "445",
            "Problem:\n\n{question}\n\n```python\n{starter_code}\n```",
        );
        preparer.resolve_row(&mut row).await.expect("resolve");
        assert_eq!(
            turns(&row),
            ["Problem:\n\nwrite fizzbuzz\n\n```python\ndef f():\n```"]
        );
    }

    /// Answers each LiveCodeBench shard URL with one distinct row and records
    /// every request, so a test can assert coverage and order.
    struct LcbStubFetcher {
        calls: std::sync::Mutex<Vec<String>>,
        fail: &'static [usize],
    }

    #[async_trait::async_trait]
    impl DatasetFetcher for LcbStubFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> Result<bytes::Bytes, DatasetError> {
            self.calls
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(url.to_string());
            let shard = LCB_URLS
                .iter()
                .position(|candidate| *candidate == url)
                .ok_or_else(|| DatasetError::Validation(format!("unexpected URL {url}")))?;
            if self.fail.contains(&shard) {
                return Err(DatasetError::Validation(format!("shard {shard} failed")));
            }
            Ok(bytes::Bytes::from(format!(
                "{{\"question_id\":{shard},\"question_content\":\"q{shard}\",\"starter_code\":\"\"}}\n"
            )))
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<bytes::Bytes, DatasetError> {
            self.fetch(url, url, bearer_token).await
        }
    }

    #[tokio::test]
    async fn lcb_prefetch_fetches_every_shard_in_url_order() {
        let fetcher = Arc::new(LcbStubFetcher {
            calls: std::sync::Mutex::new(Vec::new()),
            fail: &[],
        });
        let as_trait: Arc<dyn DatasetFetcher> = fetcher.clone();
        let preparer = Preparer::new("qualitative", as_trait, None, AcquisitionPolicy::default());
        let rows = preparer.lcb_rows().await.expect("every shard loads");
        let ids: Vec<u64> = rows
            .iter()
            .map(|row| row["question_id"].as_u64().expect("numeric id"))
            .collect();
        assert_eq!(
            ids,
            (0..LCB_URLS.len() as u64).collect::<Vec<u64>>(),
            "shard rows are concatenated in LCB_URLS order"
        );
        let calls = fetcher
            .calls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert_eq!(calls.len(), LCB_URLS.len(), "each shard is fetched once");
        for url in LCB_URLS {
            assert!(
                calls.iter().any(|call| call.as_str() == *url),
                "{url} was not fetched"
            );
        }
    }

    #[tokio::test]
    async fn lcb_prefetch_reports_the_first_failing_shard_in_url_order() {
        let fetcher = Arc::new(LcbStubFetcher {
            calls: std::sync::Mutex::new(Vec::new()),
            fail: &[4, 2],
        });
        let as_trait: Arc<dyn DatasetFetcher> = fetcher.clone();
        let preparer = Preparer::new("qualitative", as_trait, None, AcquisitionPolicy::default());
        let error = preparer
            .lcb_rows()
            .await
            .expect_err("a failing shard fails the load");
        assert!(error.to_string().contains("shard 2 failed"), "{error}");
    }

    /// An external Hugging Face source loads through a child configuration
    /// that carries the resolver's whole acquisition policy, so its requests
    /// target the injected Hub authority rather than ambient `HF_ENDPOINT`.
    #[tokio::test]
    async fn external_hf_child_load_uses_the_policy_hub_endpoint() {
        let fetcher = Arc::new(LcbStubFetcher {
            calls: std::sync::Mutex::new(Vec::new()),
            fail: &[],
        });
        let as_trait: Arc<dyn DatasetFetcher> = fetcher.clone();
        let preparer = Preparer::new(
            "qualitative",
            as_trait,
            None,
            AcquisitionPolicy::Network {
                hf_endpoint: "http://mirror.invalid".to_owned(),
                remote_cache_dir: None,
                ambient_netrc: true,
            },
        );
        preparer
            .hf_rows(
                "org/external",
                "default",
                Some("0123456789abcdef0123456789abcdef01234567"),
            )
            .await
            .expect_err("the stub refuses every non-LCB URL");
        let calls = fetcher
            .calls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(!calls.is_empty(), "the child load issued no request");
        assert!(
            calls
                .iter()
                .all(|url| url.starts_with("http://mirror.invalid/")),
            "the child load left the injected authority: {calls:?}"
        );
    }

    /// Every direct URL source arm (the row-oriented reader and the RoleBench
    /// roles object) refuses under a cache-only policy before the fetcher is
    /// touched; a URL body has no verified cache identity to serve.
    #[tokio::test]
    async fn cache_only_url_sources_never_touch_the_fetcher() {
        let fetcher = Arc::new(LcbStubFetcher {
            calls: std::sync::Mutex::new(Vec::new()),
            fail: &[],
        });
        let as_trait: Arc<dyn DatasetFetcher> = fetcher.clone();
        let preparer = Preparer::new(
            "qualitative",
            as_trait,
            Some("hf_canary_token"),
            AcquisitionPolicy::CacheOnly {
                hf_endpoint: crate::dataset::loader::hugging_face_endpoint(),
                hf_hub_cache: None,
                remote_cache_dir: None,
            },
        );
        let lcb = preparer
            .lcb_rows()
            .await
            .expect_err("a cache-only LCB shard is refused");
        let roles = preparer
            .load_external(
                source_names::ROLEBENCH_ROLES,
                "https://user:secret@raw.githubusercontent.com/roles/desc.json",
            )
            .await
            .expect_err("a cache-only RoleBench roles URL is refused");
        for error in [lcb.to_string(), roles.to_string()] {
            assert!(
                error.contains("cache-only acquisition policy"),
                "expected the cache-only refusal, got: {error}"
            );
            assert!(
                !error.contains("secret") && !error.contains("hf_canary_token"),
                "the refusal must not echo a credential: {error}"
            );
        }
        let calls = fetcher
            .calls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(calls.is_empty(), "cache-only fetched {calls:?}");
    }

    #[tokio::test]
    async fn hle_v11_arms_use_src_references_and_are_row_local() {
        let mut qualitative = temp_preparer("qualitative");
        stage_rows(
            &mut qualitative,
            "cais/hle_test",
            vec![serde_json::json!({"id": "hle_target", "question": "the hle question"})],
        );
        let mut row = placeholder_row("cais/hle", "hle_target", "ignored");
        qualitative.resolve_row(&mut row).await.expect("resolve");
        assert_eq!(turns(&row), ["the hle question"]);

        let build = || {
            let mut preparer = temp_preparer("throughput_1k");
            stage_rows(
                &mut preparer,
                "cais/hle_test",
                vec![
                    serde_json::json!({
                        "id": "hle_target",
                        "category": "math",
                        "question": "the real question",
                        "rationale": "target rationale",
                    }),
                    serde_json::json!({
                        "id": "demo_1",
                        "category": "math",
                        "question": "demo question",
                        "rationale": "demo rationale ".repeat(1000),
                    }),
                ],
            );
            stage_rows(
                &mut preparer,
                "abisee/cnn_dailymail_3.0.0",
                vec![serde_json::json!({"id": "cnn_1", "article": "the article body"})],
            );
            preparer
        };
        let tokenizer = TiktokenTokenizer::builtin();
        let prefix = tokenizer
            .encode(&format!("{HLE_HEADER_PREFIX}math:\n\n"))
            .expect("prefix")
            .len();
        let suffix = tokenizer
            .encode("\n\nQuestion: the real question\n\nAnswer: ")
            .expect("suffix")
            .len();
        let src_id = serde_json::json!({
            "target": "hle_target",
            "demos": ["demo_1"],
            "tokens": 1000 - prefix - suffix,
        })
        .to_string();

        let mut whole = build();
        let mut cnn = placeholder_row("abisee/cnn_dailymail", "cnn_1", "Summarize:\n\n{article}");
        whole.resolve_row(&mut cnn).await.expect("unrelated row");
        let mut whole_hle = placeholder_row("cais/hle", &src_id, "ignored");
        whole.resolve_row(&mut whole_hle).await.expect("whole HLE");

        let mut tier = build();
        let mut tier_hle = placeholder_row("cais/hle", &src_id, "ignored");
        tier.resolve_row(&mut tier_hle).await.expect("tier HLE");

        assert_eq!(turns(&whole_hle), turns(&tier_hle));
        let text = &turns(&whole_hle)[0];
        assert_eq!(tokenizer.encode(text).expect("resolved tokens").len(), 1000);
        assert_eq!(
            digest(text),
            "0c4e05a3d6cc249221caf904c8932ff561a793d623b8224dbdc500904b1e886a"
        );
        assert!(
            text.ends_with("\n\nQuestion: the real question\n\nAnswer: "),
            "{text:?}"
        );
    }

    #[tokio::test]
    async fn hle_invalid_config_raises_value_error() {
        let mut preparer = temp_preparer("narrative");
        let mut row = placeholder_row("cais/hle", "hle_1", "ignored");
        let error = preparer
            .resolve_row(&mut row)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("ValueError: Invalid speed_config: narrative"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn code_contests_arm_uses_description() {
        let mut preparer = temp_preparer("qualitative");
        stage_rows(
            &mut preparer,
            "deepmind/code_contests_test",
            vec![serde_json::json!({"name": "problem_1", "description": "sort an array"})],
        );
        let mut row = placeholder_row(
            "deepmind/code_contests",
            "problem_1",
            "Solve:\n\n{question}",
        );
        preparer.resolve_row(&mut row).await.expect("resolve");
        assert_eq!(turns(&row), ["Solve:\n\nsort an array"]);
    }

    #[tokio::test]
    async fn mtbench_arm_extracts_user_history() {
        let mut preparer = temp_preparer("qualitative");
        stage_rows(
            &mut preparer,
            "mtbench101/mt-bench-101_mtbench101/mt-bench-101",
            vec![
                serde_json::json!({"history": [{"user": "u0"}]}),
                serde_json::json!({"history": [{"user": "first"}, {"user": "second"}, {"user": "third"}]}),
            ],
        );
        let mut row = placeholder_row("mtbench101/mt-bench-101", "conv_1", "ignored");
        // Give the row three placeholder turns: the arm replaces them with the
        // conversation's three user messages.
        row["turns"] = serde_json::json!([format!("{TURNS_PLACEHOLDER}\n\nignored"), "x", "y",]);
        preparer.resolve_row(&mut row).await.expect("resolve");
        assert_eq!(turns(&row), ["first", "second", "third"]);
    }

    #[tokio::test]
    async fn opus_arm_formats_the_source_language_and_validates_arity() {
        let mut preparer = temp_preparer("qualitative");
        stage_rows(
            &mut preparer,
            "Helsinki-NLP/opus-100_de-en",
            vec![serde_json::json!({"translation": {"de": "Hallo", "en": "Hello"}})],
        );
        let mut row = placeholder_row(
            "Helsinki-NLP/opus-100",
            "opus_de-en_0",
            "Translate:\n\n{question}",
        );
        preparer.resolve_row(&mut row).await.expect("resolve");
        assert_eq!(turns(&row), ["Translate:\n\nHallo"]);

        let mut bad = placeholder_row("Helsinki-NLP/opus-100", "opus_de_0_extra", "{question}");
        let error = preparer
            .resolve_row(&mut bad)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("too many values to unpack (expected 3)"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn chatrag_arm_uses_the_literal_list_key() {
        let mut preparer = temp_preparer("qualitative");
        stage_rows(
            &mut preparer,
            "nvidia/ChatRAG-Bench_['hybridial', 'sqa']",
            vec![serde_json::json!({
                "ctxs": [{"text": "context"}],
                "messages": [
                    {"role": "user", "content": "q one"},
                    {"role": "user", "content": "q two"},
                ],
            })],
        );
        let mut row = placeholder_row("nvidia/ChatRAG-Bench", "chatrag_0", "ignored");
        preparer.resolve_row(&mut row).await.expect("resolve");
        let resolved = turns(&row);
        assert_eq!(resolved.len(), 2);
        assert!(
            resolved[0].contains("Context:\ncontext\n\nQuestion:\nq one"),
            "{:?}",
            resolved[0]
        );
        assert_eq!(resolved[1], "q two");
    }

    #[tokio::test]
    async fn mmlu_pro_arm_resolves_the_group_and_category_tuple() {
        assert_eq!(
            parse_mmlu_pro_src_id("mmlu_pro_(2, 'chemistry')").expect("parse src_id"),
            (2, "chemistry".to_string())
        );
        let mut preparer = temp_preparer("qualitative");
        let categories = [
            "chemistry",
            "chemistry",
            "history",
            "history",
            "chemistry",
            "chemistry",
        ];
        let rows: Vec<Value> = categories
            .iter()
            .enumerate()
            .map(|(i, category)| {
                serde_json::json!({
                    "question": format!("q{i}"),
                    "options": ["a", "b"],
                    "category": category,
                })
            })
            .collect();
        let selected: Vec<&Value> = rows
            .iter()
            .enumerate()
            .filter(|(index, row)| *index / 2 == 2 && row["category"].as_str() == Some("chemistry"))
            .map(|(_, row)| row)
            .collect();
        assert_eq!(selected.len(), 2, "group/category fixture selection");
        stage_rows(&mut preparer, "TIGER-Lab/MMLU-Pro_test", rows);
        let mut row = placeholder_row("TIGER-Lab/MMLU-Pro", "mmlu_pro_(2, 'chemistry')", "ignored");
        row["sub_category"] = serde_json::json!("chemistry");
        preparer.resolve_row(&mut row).await.expect("resolve");
        let resolved = turns(&row);
        assert_eq!(resolved.len(), 2);
        assert!(
            resolved[0].starts_with(
                "The following are multiple choice questions (with answers) about chemistry."
            ),
            "{:?}",
            resolved[0]
        );
        assert!(
            resolved[0].ends_with("Question: q4\n\nOptions: (A) a\n(B) b\n\n"),
            "{:?}",
            resolved[0]
        );
        assert_eq!(resolved[1], "Question: q5\n\nOptions: (A) a\n(B) b\n\n");
    }

    #[tokio::test]
    async fn stackselect_arm_rebuilds_under_budget() {
        let mut preparer = temp_preparer("throughput_2k");
        stage_rows(
            &mut preparer,
            "AdaLEval/stackselect_AdaLEval/stackselect",
            vec![serde_json::json!({
                "question": "Which answer?",
                "all_answers": ["first answer", "second answer", "third answer"],
            })],
        );
        let src_id = serde_json::json!({"row": 0, "answers": [2, 0]}).to_string();
        let mut row = placeholder_row("AdaLEval/stackselect", &src_id, "ignored");
        preparer.resolve_row(&mut row).await.expect("resolve");
        let resolved = turns(&row);
        assert_eq!(resolved.len(), 1);
        let tokenizer = TiktokenTokenizer::builtin();
        assert_eq!(tokenizer.encode(&resolved[0]).expect("encode").len(), 2000);
        assert_eq!(
            digest(&resolved[0]),
            "751155f6c93994b0d60c0c9352451bc91ebe084fae723c8003e4ccaa4f448d62"
        );
        assert!(
            resolved[0].starts_with(STACKSELECT_HEADER),
            "{:?}",
            resolved[0]
        );
        let third = resolved[0]
            .find("A1:\n\nthird answer")
            .expect("third answer first");
        let first = resolved[0]
            .find("A2:\n\nfirst answer")
            .expect("first answer second");
        assert!(third < first, "{:?}", resolved[0]);
        assert!(!resolved[0].contains("second answer"), "{:?}", resolved[0]);
    }

    #[tokio::test]
    async fn textsort_arm_swaps_instruction_under_budget() {
        let mut preparer = temp_preparer("throughput_1k");
        let prompt = format!("{TEXTSORT_ORIGINAL_INSTRUCTION}Part 1: aaa\n\nPart 2: bbb");
        stage_rows(
            &mut preparer,
            "AdaLEval/textsort_AdaLEval/textsort",
            vec![serde_json::json!({"prompt": prompt})],
        );
        let mut row = placeholder_row("AdaLEval/textsort", "textsort_0", "ignored");
        preparer.resolve_row(&mut row).await.expect("resolve");
        let resolved = turns(&row);
        let tokenizer = TiktokenTokenizer::builtin();
        assert_eq!(tokenizer.encode(&resolved[0]).expect("encode").len(), 1000);
        assert!(
            resolved[0].contains("write the all the parts"),
            "{:?}",
            &resolved[0][..2000]
        );
    }

    #[test]
    fn textsort_100k_trims_part_four_and_refuses_padding() {
        let tokenizer = TiktokenTokenizer::builtin();
        let part_four = "Part 4 chapter body. ".repeat(30_000);
        let source_prompt = format!(
            "{TEXTSORT_ORIGINAL_INSTRUCTION}Before the chapters.\n{part_four}\nAfter the chapters."
        );
        let prompt = textsort_prompt(&source_prompt);
        let trimmed = trim_textsort_prompt(&tokenizer, &prompt, &part_four, 100_000)
            .expect("trim the 100K prompt");
        let actual = tokenizer.encode(&trimmed).expect("encode trimmed").len();
        assert!((99_999..=100_000).contains(&actual), "{actual}");
        assert_eq!(
            digest(&trimmed),
            "52946eef0c42a07be59211cde6af99ce45760e03670144e5ce03a764c7708d1a"
        );
        assert!(trimmed.starts_with(TEXTSORT_NEW_INSTRUCTION));
        assert!(trimmed.contains("[... middle of Part 4 omitted to fit the 100K prompt ...]"));
        assert!(trimmed.ends_with("\nAfter the chapters."));

        let error = trim_textsort_prompt(&tokenizer, "short part four", "part four", 100_000)
            .expect_err("short 100K prompts are not padded");
        assert!(error.to_string().contains("cannot be trimmed"), "{error}");
    }

    #[tokio::test]
    async fn rolebench_arm_reads_scalar_questions_and_strips_role_prefixes() {
        let mut preparer = temp_preparer("qualitative");
        // The arm derives the test URL from the row's `source` by replacing
        // "tree" with "raw"; the staged key must match that derivation.
        let test_url = "ZenMoore/RoleBench/general/role_specific/test.jsonl";
        // RoleBench's pinned `test.jsonl` (revision a57ed54f) stores one
        // scalar `question` string per row -- 4750/4750 rows are strings, none
        // are lists. Consecutive rows of one conversation share the same
        // `role`; the leading-space form exercises the second prefix strip.
        let rows = vec![
            serde_json::json!({"role": "Hermione", "question": " Hermione, what is the significance of the spell \"Obliviate\" in your story?"}),
            serde_json::json!({"role": "Hermione", "question": " Hermione, what would you say to a first-year who is afraid of the Sorting Hat?"}),
            serde_json::json!({"role": "Hermione", "question": "Hermione, how do you feel about your family's hand-me-down robes?"}),
            serde_json::json!({"role": "Hermione", "question": "Hermione, this fourth row is truncated away?"}),
        ];
        stage_rows(
            &mut preparer,
            &format!("ZenMoore/RoleBench_{test_url}"),
            rows,
        );
        preparer.external.insert(
            format!("ZenMoore/RoleBench/roles_{ROLEBENCH_ROLES_URL}"),
            ExternalData::Object(
                serde_json::json!({"Hermione": ["brightest witch"]})
                    .as_object()
                    .expect("object")
                    .clone(),
            ),
        );
        // Four ids in the src_id but three placeholder turns: the id list is
        // truncated to three conversations, mirroring upstream's truncated
        // findall. Upstream emits the first selected row's question appended
        // to the formatted template, then one turn per remaining selected
        // conversation from `question.iloc[1:]`; the fourth row is dropped.
        let mut row = placeholder_row(
            "ZenMoore/RoleBench",
            "role_general_0_1_2_3",
            "You are {role_name}. {role_description_and_catchphrases}",
        );
        row["turns"] = serde_json::json!([
            format!(
                "{TURNS_PLACEHOLDER}\n\nYou are {{role_name}}. {{role_description_and_catchphrases}}"
            ),
            "x",
            "y"
        ]);
        preparer.resolve_row(&mut row).await.expect("resolve");
        let resolved = turns(&row);
        assert_eq!(
            resolved,
            [
                "You are Hermione. ['brightest witch']\n Hermione, what is the significance of the spell \"Obliviate\" in your story?"
                    .to_string(),
                " what would you say to a first-year who is afraid of the Sorting Hat?".to_string(),
                "how do you feel about your family's hand-me-down robes?".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn coser_arm_rebuilds_from_staged_rows() {
        let mut preparer = temp_preparer("qualitative");
        stage_rows(
            &mut preparer,
            "Neph0s/CoSER_Neph0s/CoSER",
            vec![serde_json::json!({
                "major_characters": ["Alice", "Bob", "Carol"],
                "character_profiles": {"Alice": "brave", "Bob": null, "Carol": "quiet"},
                "scenario": "a storm",
                "book": "Example Book",
                "key_characters": [{"name": "Carol", "motivation": "survive"}],
            })],
        );
        let mut row = placeholder_row("Neph0s/CoSER", "coser_0", "ignored");
        preparer.resolve_row(&mut row).await.expect("resolve");
        let resolved = turns(&row);
        assert_eq!(resolved.len(), 1);
        assert!(
            resolved[0].starts_with("You are Bob from Example Book."),
            "{:?}",
            resolved[0]
        );
    }

    #[tokio::test]
    async fn unmatched_source_leaves_the_placeholder_for_the_resolver() {
        let mut preparer = temp_preparer("qualitative");
        let mut row = placeholder_row("unknown/source", "x_1", "template");
        let before = row.clone();
        preparer.resolve_row(&mut row).await.expect("resolve");
        assert_eq!(row, before, "upstream has no terminal else: unchanged");
    }

    #[tokio::test]
    async fn non_placeholder_rows_pass_through() {
        let mut preparer = temp_preparer("qualitative");
        let mut row = serde_json::json!({
            "src_id": "x",
            "source": "cais/hle",
            "turns": ["already resolved"],
        });
        let before = row.clone();
        preparer.resolve_row(&mut row).await.expect("resolve");
        assert_eq!(row, before);
    }

    #[tokio::test]
    async fn empty_turns_raise_index_error() {
        let mut preparer = temp_preparer("qualitative");
        let mut row = serde_json::json!({"src_id": "x", "source": "cais/hle", "turns": []});
        let error = preparer
            .resolve_row(&mut row)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("IndexError: list index out of range"),
            "{error}"
        );
    }

    #[test]
    fn parse_rows_accepts_arrays_and_jsonl() {
        let array = parse_rows(br#"[{"a": 1}, {"a": 2}]"#).expect("array");
        assert_eq!(array.len(), 2);
        let jsonl = parse_rows(b"{\"a\": 1}\n\n{\"a\": 2}\n").expect("jsonl");
        assert_eq!(jsonl.len(), 2);
        let object = parse_rows(br#"{"a": 1}"#).expect("object");
        assert_eq!(object.len(), 1);
        assert!(parse_rows(b"{\"a\": 1}\n{bad json}\n").is_err());
    }

    /// Serves both Hugging Face acquisition routes and records every URL, so a
    /// test proves which route ran rather than inferring it from content.
    struct HfRouteStubFetcher {
        requested: std::sync::Mutex<Vec<String>>,
    }

    impl HfRouteStubFetcher {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                requested: std::sync::Mutex::new(Vec::new()),
            })
        }

        fn hit(&self, needle: &str) -> bool {
            self.requested
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .iter()
                .any(|url| url.contains(needle))
        }
    }

    #[async_trait::async_trait]
    impl DatasetFetcher for HfRouteStubFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> Result<bytes::Bytes, DatasetError> {
            self.requested
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(url.to_owned());
            if url.contains("/api/datasets/") {
                return Ok(bytes::Bytes::from(
                    serde_json::json!({
                        "sha": "0123456789abcdef0123456789abcdef01234567",
                        "siblings": [{ "rfilename": "data/test.jsonl" }],
                    })
                    .to_string(),
                ));
            }
            if url.contains("/info?") {
                return Ok(bytes::Bytes::from(
                    serde_json::json!({
                        "dataset_info": { "default": { "splits": { "test": {} } } },
                    })
                    .to_string(),
                ));
            }
            if url.contains("/rows") {
                return Ok(bytes::Bytes::from(
                    serde_json::json!({
                        "num_rows_total": 1,
                        "rows": [{ "row": { "id": 1, "text": "viewer row" } }],
                    })
                    .to_string(),
                ));
            }
            if url.ends_with("data/test.jsonl") {
                return Ok(bytes::Bytes::from("{\"id\":2,\"text\":\"artifact row\"}\n"));
            }
            Err(DatasetError::Validation(format!("unexpected url {url}")))
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<bytes::Bytes, DatasetError> {
            self.fetch(url, url, bearer_token).await
        }
    }

    /// The SPEED-Bench external Hugging Face fetch is a production
    /// `LoadConfig` construction site. This drives the real acquisition through
    /// it under each `AIPERF_DATASET_HF_ROUTE` value, so a dropped environment
    /// assignment or a route that no longer reaches the fetcher fails here.
    #[test]
    fn hf_rows_reads_the_acquisition_route_from_the_environment() {
        use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};

        // The route variable is read through `hf_route_from_env` by the graph
        // input tests, which take no lock, so the guard below only serializes
        // this test against itself. Run alone.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::hf_rows_reads_the_acquisition_route_from_the_environment"
            ),
            &[],
        ) {
            return;
        }

        // A current-thread runtime inside a synchronous test keeps the
        // process-global env guard off an `.await` point
        // (`clippy::await_holding_lock`), while the single-threaded run keeps
        // the variable stable for the whole acquisition.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let _lock = env_lock();
        {
            let _unset = EnvVarRestore::unset(aiperf_core::config::model::dataset::HF_ROUTE_ENV);
            let fetcher = HfRouteStubFetcher::new();
            let preparer = Preparer::new(
                "qualitative",
                fetcher.clone(),
                None,
                AcquisitionPolicy::default(),
            );
            let rows = runtime
                .block_on(preparer.hf_rows("abisee/cnn_dailymail_3.0.0", "default", None))
                .expect("the default Viewer route loads");
            assert_eq!(rows[0]["text"], "viewer row");
            assert!(fetcher.hit("/rows"), "the default must page the Viewer");
            assert!(
                !fetcher.hit("/api/datasets/"),
                "the default must not read repository artifacts"
            );
        }
        {
            let _set =
                EnvVarRestore::set(aiperf_core::config::model::dataset::HF_ROUTE_ENV, "auto");
            let fetcher = HfRouteStubFetcher::new();
            let preparer = Preparer::new(
                "qualitative",
                fetcher.clone(),
                None,
                AcquisitionPolicy::default(),
            );
            let rows = runtime
                .block_on(preparer.hf_rows("abisee/cnn_dailymail_3.0.0", "default", None))
                .expect("the auto artifact route loads");
            assert_eq!(rows[0]["text"], "artifact row");
            assert!(
                fetcher.hit("/api/datasets/"),
                "auto must read the repository artifacts for a text-only source"
            );
            assert!(!fetcher.hit("/rows"), "auto must not page the Viewer here");
        }
        {
            let _set = EnvVarRestore::set(
                aiperf_core::config::model::dataset::HF_ROUTE_ENV,
                "artifact",
            );
            let fetcher = HfRouteStubFetcher::new();
            let preparer = Preparer::new(
                "qualitative",
                fetcher.clone(),
                None,
                AcquisitionPolicy::default(),
            );
            let error = runtime
                .block_on(preparer.hf_rows("abisee/cnn_dailymail_3.0.0", "default", None))
                .expect_err("an unpinned artifact source must fail closed");
            assert!(
                error.to_string().contains("AIPERF_DATASET_HF_ROUTE"),
                "the failure must name the variable: {error}"
            );
            assert!(
                fetcher.requested.lock().unwrap().is_empty(),
                "the failure must precede every fetch"
            );
        }
    }
}
