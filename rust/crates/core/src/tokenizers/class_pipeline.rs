// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tokenizer-class text pipelines.
//!
//! transformers 5 (the upstream Python oracle pins 5.15.1) resolves
//! `tokenizer_config.json`'s `tokenizer_class` together with `config.json`'s
//! `model_type`. A dedicated class can rebuild the normalizer, pre-tokenizer
//! and decoder instead of retaining the raw `tokenizer.json` pipeline. In
//! transformers 5.15.1, `LlamaTokenizerFast` aliases `LlamaTokenizer`, but
//! `AutoTokenizer` first compares the Hub class with the class registered for
//! the model type. When no `auto_map.AutoTokenizer` mapping is declared and the
//! registered class is the generic `TokenizersBackend` (DeepSeek V2/V3/V3.2/V4,
//! Mistral, Mixtral, Phi-3, Nemotron and the other types in
//! [`GENERIC_BACKEND_MODEL_TYPES`]), the Hub class is ignored and the raw
//! `tokenizer.json` pipeline applies instead. A `qwen2` repository, or one whose
//! Hub class is `Qwen2Tokenizer`, loads as `Qwen2Tokenizer`, which rebuilds its
//! own pipeline over the file's vocabulary and merges. Before any of this, a
//! `name_or_path` matching `MODEL_IDS_TO_TOKENIZERS_BACKEND` (for example
//! `deepseek-ai/deepseek-r1-distill-*`) loads as `TokenizersBackend`.

use serde_json::Value;
use tokenizers::Tokenizer;
use tokenizers::decoders::DecoderWrapper;
use tokenizers::decoders::byte_fallback::ByteFallback;
use tokenizers::decoders::byte_level::ByteLevel;
use tokenizers::decoders::fuse::Fuse;
use tokenizers::decoders::sequence::Sequence as DecoderSequence;
use tokenizers::decoders::strip::Strip;
use tokenizers::models::ModelWrapper;
use tokenizers::models::bpe::{BPE, BpeBuilder, Merges, Vocab};
use tokenizers::normalizers::NormalizerWrapper;
use tokenizers::normalizers::replace::Replace;
use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokenizerSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::tokenizer::normalizer::SplitDelimiterBehavior;

use crate::model::exchange::TokenizerError;
use crate::model::exchange::TokenizerResult;

/// SentencePiece word-boundary marker.
const METASPACE: char = '\u{2581}';

/// Model types whose `AutoTokenizer` registration is the generic
/// `TokenizersBackend` in transformers 5.15.1 (`TOKENIZER_MAPPING_NAMES` after
/// `MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS` is folded in), sorted for binary
/// search. A repository of one of these types keeps its raw `tokenizer.json`
/// pipeline whatever Llama class its Hub config declares, unless it declares an
/// `auto_map.AutoTokenizer` mapping.
///
/// The pinned oracle's `TOKENIZER_MAPPING_NAMES` entries whose class is
/// `TokenizersBackend`, `PythonBackend`, `PreTrainedTokenizerFast` or
/// `MistralCommonBackend`, as captured from the oracle-locked wheel by
/// `rust/tools/capture_transformers_tokenizer_backends.py` into
/// `tests/fixtures/oracle_tokenizer_backends.json` (wheel and source SHA-256
/// recorded there); `generic_backend_table_matches_the_pinned_oracle_capture`
/// keeps this table equal to that committed capture, and the script's `--check`
/// re-derives the capture from the wheel. `qwen2` is not in the table: the
/// oracle registers `Qwen2Tokenizer` for it (see [`QWEN2_MODEL_TYPE`]).
const GENERIC_BACKEND_MODEL_TYPES: &[&str] = &[
    "EvollaModel",
    "arctic",
    "aria",
    "bigbird_pegasus",
    "camembertv2-base",
    "chameleon",
    "chatlm",
    "cohere_asr",
    "deepseek_ocr",
    "deepseek_ocr2",
    "deepseek_v2",
    "deepseek_v3",
    "deepseek_v32",
    "deepseek_v4",
    "deepseek_vl",
    "deepseek_vl_hybrid",
    "deepseek_vl_v2",
    "ernie4_5",
    "ernie4_5_moe",
    "flex_olmo",
    "fuyu",
    "glm",
    "glm4",
    "glm4_moe",
    "glm4_moe_lite",
    "glm4v",
    "glm4v_moe",
    "glm_image",
    "glmasr",
    "got_ocr2",
    "gpt_bigcode",
    "granite",
    "granitemoe",
    "granitemoehybrid",
    "granitemoeshared",
    "h2ovl_chat",
    "hyperclovax",
    "hyperclovax_vlm",
    "internlm2",
    "jamba",
    "janus",
    "kimi_k25",
    "kosmos-2",
    "llava",
    "llava_next",
    "mimo_v2_flash",
    "minicpm3",
    "minicpmv",
    "minicpmv4_6",
    "minimax_m2",
    "ministral",
    "ministral3",
    "mistral",
    "mistral3",
    "mixtral",
    "modernbert",
    "molmo",
    "molmo2",
    "nemotron",
    "nvfp4",
    "nystromformer",
    "olmo2",
    "olmo3",
    "olmo_hybrid",
    "opencua",
    "openvla",
    "paddleocr_vl",
    "pegasus_x",
    "persimmon",
    "phi3",
    "phi3_v",
    "phimoe",
    "pix2struct",
    "pixtral",
    "smolvlm",
    "stablelm",
    "step3_vl",
    "step3p5",
    "umt5",
    "vipllava",
    "vision-encoder-decoder",
    "voxtral",
    "voxtral_realtime",
    "xlm-roberta-xl",
];

/// The only model type on `MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS` whose
/// registration is a dedicated class rather than the generic backend (the
/// capture records it as `Qwen2Tokenizer`). Without an `auto_map.AutoTokenizer`
/// mapping, `AutoTokenizer` loads such a repository as `Qwen2Tokenizer` whatever
/// its Hub class says: a mismatching class is replaced by the registration
/// (`tokenization_auto.py:805-836`), and a matching or absent one reaches the
/// same class through the model-type mapping.
const QWEN2_MODEL_TYPE: &str = "qwen2";

/// `MODEL_IDS_TO_TOKENIZERS_BACKEND` in the pinned oracle
/// (`tokenization_auto.py:422-430`, recorded in the capture): without an
/// `auto_map.AutoTokenizer` mapping, a lowercased `name_or_path` matching one of
/// these `fnmatch` patterns loads as `TokenizersBackend` before any class lookup
/// (`:792-799`). `name_or_path` is the string `AutoTokenizer` received: the
/// Hugging Face repository id when AIPerf loads online, but the snapshot or
/// local directory path offline, which these patterns never match.
const MODEL_IDS_TO_TOKENIZERS_BACKEND: &[&str] = &[
    "deepseek-ai/deepseek-r1-distill-*",
    "deepseek-ai/deepseek-coder-*",
    "allenai/dolma2-tokenizer",
    "google/umt5-small",
    "salesforce/blip2-opt-*",
    "salesforce/blip2-flan-t5-*",
    "salesforce/instructblip-flan-t5-*",
];

/// `Qwen2Tokenizer`'s `PRETOKENIZE_REGEX` (transformers 5.15.1
/// `models/qwen2/tokenization_qwen2.py:33`).
const QWEN2_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Whether `AutoTokenizer` loads `name_or_path` as `TokenizersBackend` by its
/// repository id alone. Python's `fnmatch` over a lowercased name: `*` matches
/// any run of characters, including `/`, and the whole name must match.
fn is_tokenizers_backend_repository(name_or_path: &str) -> bool {
    let name = name_or_path.to_lowercase();
    MODEL_IDS_TO_TOKENIZERS_BACKEND
        .iter()
        .any(|pattern| glob_matches(pattern.as_bytes(), name.as_bytes()))
}

/// `fnmatch` for patterns made of literals and `*` (the only metacharacter the
/// pinned patterns use; a test keeps it that way).
fn glob_matches(pattern: &[u8], name: &[u8]) -> bool {
    match pattern.split_first() {
        None => name.is_empty(),
        Some((b'*', rest)) => (0..=name.len()).any(|skip| glob_matches(rest, &name[skip..])),
        Some((byte, rest)) => name
            .split_first()
            .is_some_and(|(first, remainder)| first == byte && glob_matches(rest, remainder)),
    }
}

/// The text pipeline a tokenizer class imposes over `tokenizer.json`.
///
/// This is also a binding's class-selection identity for prepared-artifact
/// compatibility: it serializes as `{"pipeline": "from_file"}`,
/// `{"pipeline": "llama", "add_prefix_space": .., "legacy": ..}` or
/// `{"pipeline": "qwen2", "add_prefix_space": ..}`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "pipeline", rename_all = "snake_case")]
pub enum ClassPipeline {
    /// No class override: `tokenizer.json`'s own pipeline applies
    /// (`TokenizersBackend`/`PreTrainedTokenizerFast`, or no config).
    #[default]
    FromFile,
    /// transformers 5 `LlamaTokenizer`: the file's vocabulary and merges in a
    /// BPE with `fuse_unk` and byte fallback but no unknown token or affixes,
    /// no normalizer, `Metaspace(replacement="▁", prepend_scheme, split=False)`,
    /// and a `Replace("▁", " ") + ByteFallback + Fuse [+ Strip(" ", 1, 0)]`
    /// decoder.
    Llama {
        /// `add_prefix_space` (`None` defaults to `true`).
        add_prefix_space: bool,
        /// `legacy` (absent defaults to `false`): selects `always` over `first`.
        legacy: bool,
    },
    /// transformers 5 `Qwen2Tokenizer` (`tokenization_qwen2.py:41-98`): the
    /// file's vocabulary and merges in a BPE with empty affixes and no byte
    /// fallback, dropout or unknown token, an `NFC` normalizer, a
    /// `Split(PRETOKENIZE_REGEX, isolated) + ByteLevel(use_regex=False)`
    /// pre-tokenizer and a `ByteLevel` decoder. The file's post-processor and
    /// added tokens are kept. This pipeline retains file padding and truncation;
    /// the shared loader clears them afterward for default encode calls.
    Qwen2 {
        /// `add_prefix_space` (absent defaults to `false`).
        add_prefix_space: bool,
    },
}

impl ClassPipeline {
    /// Resolve the class pipeline from the repository's tokenizer and model
    /// configs and the `name_or_path` `AutoTokenizer` would receive for it.
    pub(crate) fn from_repository_configs(
        tokenizer_config: Option<&Value>,
        model_config: Option<&Value>,
        name_or_path: &str,
    ) -> Self {
        let model_type = model_config
            .and_then(|config| config.get("model_type"))
            .and_then(Value::as_str);
        let has_auto_tokenizer =
            tokenizer_config.is_some_and(|config| match config.get("auto_map") {
                Some(Value::Object(auto_map)) => auto_map
                    .get("AutoTokenizer")
                    .is_some_and(|tokenizer| !tokenizer.is_null()),
                Some(Value::Array(_)) => true,
                _ => false,
            });
        if !has_auto_tokenizer {
            if is_tokenizers_backend_repository(name_or_path) {
                return Self::FromFile;
            }
            match model_type {
                Some(QWEN2_MODEL_TYPE) => return Self::qwen2(tokenizer_config),
                // These model types resolve to TokenizersBackend before the
                // LlamaTokenizerFast alias is considered.
                Some(model_type)
                    if GENERIC_BACKEND_MODEL_TYPES
                        .binary_search(&model_type)
                        .is_ok() =>
                {
                    return Self::FromFile;
                }
                _ => {}
            }
        }
        let Some(tokenizer_config) = tokenizer_config else {
            return Self::FromFile;
        };
        match tokenizer_config
            .get("tokenizer_class")
            .and_then(Value::as_str)
        {
            // A dedicated model type either registers this class or, being
            // off `MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS`, trusts it.
            Some("Qwen2Tokenizer" | "Qwen2TokenizerFast") => Self::qwen2(Some(tokenizer_config)),
            Some("LlamaTokenizer" | "LlamaTokenizerFast") => Self::Llama {
                add_prefix_space: tokenizer_config
                    .get("add_prefix_space")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                legacy: tokenizer_config
                    .get("legacy")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            },
            _ => Self::FromFile,
        }
    }

    fn qwen2(tokenizer_config: Option<&Value>) -> Self {
        Self::Qwen2 {
            add_prefix_space: tokenizer_config
                .and_then(|config| config.get("add_prefix_space"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }
    }

    /// transformers' `_get_prepend_scheme(add_prefix_space, tokenizer)`.
    fn prepend_scheme(add_prefix_space: bool, legacy: bool) -> PrependScheme {
        match (add_prefix_space, legacy) {
            (false, _) => PrependScheme::Never,
            (true, true) => PrependScheme::Always,
            (true, false) => PrependScheme::First,
        }
    }

    /// Install this class's pipeline on a freshly loaded raw tokenizer. Both
    /// classes rebuild a BPE model, so a non-BPE file keeps its own pipeline
    /// rather than guessing.
    pub(crate) fn apply(self, raw: &mut Tokenizer) -> TokenizerResult<()> {
        if !matches!(raw.get_model(), ModelWrapper::BPE(_)) {
            return Ok(());
        }
        match self {
            Self::FromFile => Ok(()),
            Self::Llama {
                add_prefix_space,
                legacy,
            } => Self::apply_llama(raw, add_prefix_space, legacy),
            Self::Qwen2 { add_prefix_space } => Self::apply_qwen2(raw, add_prefix_space),
        }
    }

    fn apply_llama(
        raw: &mut Tokenizer,
        add_prefix_space: bool,
        legacy: bool,
    ) -> TokenizerResult<()> {
        // `LlamaTokenizer.__init__` builds `BPE(vocab, merges, fuse_unk=True,
        // byte_fallback=True, dropout=None)`: no `unk_token`, no affixes.
        Self::rebuild_bpe(raw, "llama", None, |builder| {
            builder.fuse_unk(true).byte_fallback(true)
        })?;
        // tokenizers 0.23 refreshes the added vocabulary's normalized tokens
        // when the normalizer is replaced, so this returns `Result`; dropping it
        // would leave the vocabulary inconsistent with the new normalizer.
        raw.with_normalizer(None::<NormalizerWrapper>)
            .map_err(|error| TokenizerError::Load(format!("llama normalizer: {error}")))?;
        raw.with_pre_tokenizer(Some(Metaspace::new(
            METASPACE,
            Self::prepend_scheme(add_prefix_space, legacy),
            false,
        )));
        let replace = Replace::new(METASPACE.to_string(), " ")
            .map_err(|error| TokenizerError::Load(format!("llama decoder: {error}")))?;
        let mut decoders = vec![
            DecoderWrapper::Replace(replace),
            DecoderWrapper::ByteFallback(ByteFallback::new()),
            DecoderWrapper::Fuse(Fuse::new()),
        ];
        if add_prefix_space {
            decoders.push(DecoderWrapper::Strip(Strip::new(' ', 1, 0)));
        }
        raw.with_decoder(Some(DecoderSequence::new(decoders)));
        Ok(())
    }

    fn apply_qwen2(raw: &mut Tokenizer, add_prefix_space: bool) -> TokenizerResult<()> {
        // `Qwen2Tokenizer.__init__` builds `BPE(vocab, merges, dropout=None,
        // unk_token=None, continuing_subword_prefix="", end_of_word_suffix="",
        // fuse_unk=False, byte_fallback=False)`.
        Self::rebuild_bpe(raw, "qwen2", Some(""), |builder| {
            builder.end_of_word_suffix(String::new())
        })?;
        raw.with_normalizer(Some(NFC))
            .map_err(|error| TokenizerError::Load(format!("qwen2 normalizer: {error}")))?;
        let split = Split::new(
            SplitPattern::Regex(QWEN2_PRETOKENIZE_REGEX.to_owned()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|error| TokenizerError::Load(format!("qwen2 pre-tokenizer: {error}")))?;
        raw.with_pre_tokenizer(Some(PreTokenizerSequence::new(vec![
            PreTokenizerWrapper::Split(split),
            PreTokenizerWrapper::ByteLevel(ByteLevel::new(add_prefix_space, true, false)),
        ])));
        raw.with_decoder(Some(ByteLevel::default()));
        Ok(())
    }

    /// Replace the file's BPE with a fresh model over its vocabulary and
    /// rank-ordered merge strings, configured as the class's `__init__`
    /// configures `BPE(vocab, merges, ...)`; every option left unset keeps the
    /// `tokenizers` default, as it does there. Resetting a clone's options
    /// instead would keep the merge targets the file's
    /// `continuing_subword_prefix` compiled in while serializing as the new
    /// options, so encoding and the effective-tokenizer identity would
    /// disagree. A merge whose rebuilt target is not in the vocabulary fails
    /// the load, as it fails the oracle's constructor.
    ///
    /// `continuing_subword_prefix` is set here rather than in `configure`
    /// because the merge targets depend on it and are checked before building.
    fn rebuild_bpe(
        raw: &mut Tokenizer,
        class: &str,
        continuing_subword_prefix: Option<&str>,
        configure: impl FnOnce(BpeBuilder) -> BpeBuilder,
    ) -> TokenizerResult<()> {
        let ModelWrapper::BPE(file_bpe) = raw.get_model() else {
            return Ok(());
        };
        let load_error = |source: &dyn std::fmt::Display| {
            TokenizerError::Load(format!("{class} model rebuild: {source}"))
        };
        // Serialization lists the merges by rank as their token strings.
        let mut serialized = serde_json::to_value(file_bpe).map_err(|e| load_error(&e))?;
        let merges: Merges =
            serde_json::from_value(serialized["merges"].take()).map_err(|e| load_error(&e))?;
        let vocab: Vocab = file_bpe.get_vocab().into_iter().collect();
        Self::check_merge_targets(&vocab, &merges, continuing_subword_prefix)
            .map_err(|e| load_error(&e))?;
        let mut builder = BPE::builder().vocab_and_merges(vocab, merges);
        if let Some(prefix) = continuing_subword_prefix {
            builder = builder.continuing_subword_prefix(prefix.to_owned());
        }
        let rebuilt: BPE = configure(builder).build().map_err(|e| load_error(&e))?;
        raw.with_model(rebuilt);
        Ok(())
    }

    /// Require every merge's pieces and its target under
    /// `continuing_subword_prefix` to be in the vocabulary, as `BpeBuilder`
    /// does. Checking first matters: the pinned `tokenizers` builder writes
    /// each target into a buffer sized to the longest vocabulary token before
    /// looking it up, so a missing target longer than every token (a file merge
    /// `a ##b` rebuilt without its `##` prefix needs `a##b`) panics instead of
    /// returning its error, and a right piece shorter than the prefix
    /// underflows. The oracle's constructor fails the load in both cases.
    fn check_merge_targets(
        vocab: &Vocab,
        merges: &Merges,
        continuing_subword_prefix: Option<&str>,
    ) -> Result<(), String> {
        let prefix_len = continuing_subword_prefix.map_or(0, str::len);
        for (left, right) in merges {
            for piece in [left, right] {
                if !vocab.contains_key(piece) {
                    return Err(format!("merge piece `{piece}` is not in the vocabulary"));
                }
            }
            let Some(suffix) = right.get(prefix_len..) else {
                return Err(format!(
                    "merge `{left} {right}` is shorter than its continuing-subword prefix"
                ));
            };
            let target = format!("{left}{suffix}");
            if !vocab.contains_key(&target) {
                return Err(format!(
                    "merge `{left} {right}` target `{target}` is not in the vocabulary"
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A local directory path, which matches no repository-id rule.
    const LOCAL: &str = "/models/snapshot";

    fn resolve(
        tokenizer_config: Option<Value>,
        model_type: Option<&str>,
        name_or_path: &str,
    ) -> ClassPipeline {
        let model_config = model_type.map(|model_type| json!({"model_type": model_type}));
        ClassPipeline::from_repository_configs(
            tokenizer_config.as_ref(),
            model_config.as_ref(),
            name_or_path,
        )
    }

    #[test]
    fn llama_classes_resolve_transformers_defaults() {
        let resolve =
            |config: Value| ClassPipeline::from_repository_configs(Some(&config), None, LOCAL);
        assert_eq!(
            resolve(json!({"tokenizer_class": "LlamaTokenizer", "legacy": false})),
            ClassPipeline::Llama {
                add_prefix_space: true,
                legacy: false
            }
        );
        assert_eq!(
            resolve(json!({"tokenizer_class": "LlamaTokenizerFast"})),
            ClassPipeline::Llama {
                add_prefix_space: true,
                legacy: false
            }
        );
        assert_eq!(
            resolve(json!({"tokenizer_class": "PreTrainedTokenizerFast"})),
            ClassPipeline::FromFile
        );
        assert_eq!(
            ClassPipeline::from_repository_configs(None, None, LOCAL),
            ClassPipeline::FromFile
        );
    }

    /// The table equals the committed capture of the oracle-locked
    /// transformers wheel. The capture is a manual artifact: CI compares the
    /// table with it, and `capture_transformers_tokenizer_backends.py
    /// --check` re-derives it from the wheel. `qwen2` is the only type on the
    /// incorrect-Hub-class list with a dedicated registration, which is why it
    /// selects `Qwen2Tokenizer` instead of joining the table; the repository-id
    /// patterns are captured from the same source.
    #[test]
    fn generic_backend_table_matches_the_pinned_oracle_capture() {
        let capture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/oracle_tokenizer_backends.json"
        ))
        .expect("oracle capture is JSON");
        assert_eq!(capture["oracle_revision"], "a56e9873");
        assert_eq!(capture["transformers_version"], "5.15.1");
        let captured: Vec<&str> = capture["generic_backend_model_types"]
            .as_array()
            .expect("captured model types")
            .iter()
            .map(|model_type| model_type.as_str().expect("model type string"))
            .collect();
        assert_eq!(GENERIC_BACKEND_MODEL_TYPES, captured.as_slice());
        assert_eq!(capture["registrations"]["qwen2"], "Qwen2Tokenizer");
        let dedicated: Vec<&str> = capture["models_with_incorrect_hub_tokenizer_class"]
            .as_array()
            .expect("captured incorrect-Hub-class types")
            .iter()
            .map(|model_type| model_type.as_str().expect("model type string"))
            .filter(|model_type| !captured.contains(model_type))
            .collect();
        assert_eq!(dedicated, [QWEN2_MODEL_TYPE]);
        let repository_ids: Vec<&str> = capture["model_ids_to_tokenizers_backend"]
            .as_array()
            .expect("captured repository-id patterns")
            .iter()
            .map(|pattern| pattern.as_str().expect("pattern string"))
            .collect();
        assert_eq!(MODEL_IDS_TO_TOKENIZERS_BACKEND, repository_ids.as_slice());
    }

    #[test]
    fn generic_backend_model_types_are_sorted_and_unique() {
        assert!(
            GENERIC_BACKEND_MODEL_TYPES
                .windows(2)
                .all(|pair| pair[0] < pair[1]),
            "binary search requires a strictly sorted table"
        );
    }

    #[test]
    fn generic_backend_model_types_select_the_raw_pipeline_before_the_llama_alias() {
        // Every type below is in the oracle capture. For a generic
        // registration, the pinned `AutoTokenizer.from_pretrained`
        // (`tokenization_auto.py` lines 805-848 in the captured source, whose
        // SHA-256 the capture records) loads a mismatching Hub class with no
        // auto_map as TokenizersBackend; this selection rule is read from the
        // source, not captured as data. `llama`, `gemma`, `idefics` and
        // unregistered types load as LlamaTokenizer and are asserted to stay on
        // the Llama rebuild.
        for model_type in [
            "deepseek_v2",
            "deepseek_v3",
            "deepseek_v32",
            "deepseek_v4",
            "mistral",
            "mixtral",
            "phi3",
            "nemotron",
            "internlm2",
        ] {
            let tokenizer_config = json!({"tokenizer_class": "LlamaTokenizerFast"});
            let model_config = json!({"model_type": model_type});
            assert_eq!(
                ClassPipeline::from_repository_configs(
                    Some(&tokenizer_config),
                    Some(&model_config),
                    LOCAL,
                ),
                ClassPipeline::FromFile,
                "{model_type} must keep the raw tokenizer.json pipeline"
            );
        }

        let tokenizer_config = json!({"tokenizer_class": "LlamaTokenizerFast"});
        for model_type in [
            "llama",
            "gemma",
            "idefics",
            "a-model-type-nobody-registered",
        ] {
            let model_config = json!({"model_type": model_type});
            assert_eq!(
                ClassPipeline::from_repository_configs(
                    Some(&tokenizer_config),
                    Some(&model_config),
                    LOCAL,
                ),
                ClassPipeline::Llama {
                    add_prefix_space: true,
                    legacy: false
                },
                "{model_type}: the LlamaTokenizerFast alias still rebuilds ordinary Llama pipelines"
            );
        }
    }

    #[test]
    fn deepseek_auto_tokenizer_mapping_skips_the_generic_backend_override() {
        let model_config = json!({"model_type": "deepseek_v3"});
        for auto_map in [
            json!({"AutoTokenizer": "example--Tokenizer"}),
            json!(["example--Tokenizer"]),
        ] {
            let tokenizer_config = json!({
                "tokenizer_class": "LlamaTokenizerFast",
                "auto_map": auto_map,
            });
            assert_eq!(
                ClassPipeline::from_repository_configs(
                    Some(&tokenizer_config),
                    Some(&model_config),
                    LOCAL,
                ),
                ClassPipeline::Llama {
                    add_prefix_space: true,
                    legacy: false
                },
                "an AutoTokenizer mapping must bypass the incorrect-Hub-class override"
            );
        }

        let tokenizer_config = json!({
            "tokenizer_class": "LlamaTokenizerFast",
            "auto_map": {"AutoConfig": "example--Config"},
        });
        assert_eq!(
            ClassPipeline::from_repository_configs(
                Some(&tokenizer_config),
                Some(&model_config),
                LOCAL
            ),
            ClassPipeline::FromFile,
            "other auto_map entries do not suppress the AutoTokenizer class override"
        );
    }

    /// Each case was loaded by the pinned transformers 5.15.1 `AutoTokenizer`
    /// (`type(tokenizer).__name__` noted); `huggingface.rs` pins the token ids.
    #[test]
    fn qwen2_selection_follows_the_oracle_class_resolution() {
        let qwen2 = ClassPipeline::Qwen2 {
            add_prefix_space: false,
        };
        let llama_fast = json!({"tokenizer_class": "LlamaTokenizerFast", "legacy": true});
        // qwen2 with a mismatching Llama class, no tokenizer_config.json, or
        // one without a class: Qwen2Tokenizer.
        assert_eq!(
            resolve(Some(llama_fast.clone()), Some("qwen2"), LOCAL),
            qwen2
        );
        assert_eq!(resolve(None, Some("qwen2"), LOCAL), qwen2);
        assert_eq!(
            resolve(Some(json!({"legacy": true})), Some("qwen2"), LOCAL),
            qwen2
        );
        // The Qwen2 class with no config.json, or on a dedicated model type that
        // trusts its Hub class: Qwen2Tokenizer.
        let qwen2_fast = json!({"tokenizer_class": "Qwen2TokenizerFast"});
        assert_eq!(
            resolve(
                Some(json!({"tokenizer_class": "Qwen2Tokenizer"})),
                None,
                LOCAL
            ),
            qwen2
        );
        assert_eq!(
            resolve(Some(qwen2_fast.clone()), Some("llama"), LOCAL),
            qwen2
        );
        // The Qwen2 class on a generic-backend type: TokenizersBackend.
        assert_eq!(
            resolve(Some(qwen2_fast), Some("deepseek_v3"), LOCAL),
            ClassPipeline::FromFile
        );
        assert_eq!(
            resolve(
                Some(json!({"tokenizer_class": "Qwen2Tokenizer", "add_prefix_space": true})),
                Some("qwen2"),
                LOCAL
            ),
            ClassPipeline::Qwen2 {
                add_prefix_space: true
            }
        );
    }

    #[test]
    fn tokenizers_backend_repository_ids_take_precedence_without_an_auto_tokenizer_mapping() {
        let llama_fast = json!({"tokenizer_class": "LlamaTokenizerFast", "legacy": true});
        let llama = ClassPipeline::Llama {
            add_prefix_space: true,
            legacy: true,
        };
        for (repository, model_type) in [
            ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "llama"),
            ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "qwen2"),
            ("deepseek-ai/deepseek-coder-6.7b-instruct", "llama"),
        ] {
            assert_eq!(
                resolve(Some(llama_fast.clone()), Some(model_type), repository),
                ClassPipeline::FromFile,
                "{repository}: the oracle loads the repository id as TokenizersBackend"
            );
        }
        // Offline the oracle passes the snapshot path, which no pattern
        // matches; a non-matching DeepSeek id keeps the class lookup too.
        for name_or_path in [
            "/hf/hub/models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B/snapshots/6a6f4aa4197940add57724a7707d069478df56b1",
            "deepseek-ai/DeepSeek-V3-other",
        ] {
            assert_eq!(
                resolve(Some(llama_fast.clone()), Some("llama"), name_or_path),
                llama
            );
        }
        assert_eq!(
            resolve(
                Some(llama_fast.clone()),
                Some("qwen2"),
                "/hf/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
            ),
            ClassPipeline::Qwen2 {
                add_prefix_space: false
            }
        );
        // An AutoTokenizer mapping disables the repository-id rule.
        let mapped = json!({
            "tokenizer_class": "LlamaTokenizerFast",
            "legacy": true,
            "auto_map": {"AutoTokenizer": [null, "example.Tokenizer"]},
        });
        assert_eq!(
            resolve(
                Some(mapped),
                Some("llama"),
                "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
            ),
            llama
        );
    }

    #[test]
    fn repository_id_patterns_match_like_fnmatch() {
        assert!(
            MODEL_IDS_TO_TOKENIZERS_BACKEND.iter().all(|pattern| pattern
                .bytes()
                .all(|byte| !matches!(byte, b'?' | b'[' | b']'))),
            "glob_matches implements only `*`; a new metacharacter needs fnmatch semantics"
        );
        assert!(is_tokenizers_backend_repository(
            "DEEPSEEK-AI/DeepSeek-Coder-1.3b-base"
        ));
        assert!(is_tokenizers_backend_repository(
            "deepseek-ai/deepseek-r1-distill-"
        ));
        assert!(is_tokenizers_backend_repository("allenai/dolma2-tokenizer"));
        assert!(is_tokenizers_backend_repository(
            "salesforce/blip2-opt-2.7b/extra"
        ));
        assert!(!is_tokenizers_backend_repository(
            "allenai/dolma2-tokenizer-v2"
        ));
        assert!(!is_tokenizers_backend_repository(
            "./deepseek-ai/deepseek-coder-1.3b"
        ));
        assert!(!is_tokenizers_backend_repository("google/umt5-small "));
        assert!(!is_tokenizers_backend_repository(""));
    }

    #[test]
    fn prepend_scheme_follows_transformers() {
        assert_eq!(
            ClassPipeline::prepend_scheme(true, false),
            PrependScheme::First
        );
        assert_eq!(
            ClassPipeline::prepend_scheme(true, true),
            PrependScheme::Always
        );
        assert_eq!(
            ClassPipeline::prepend_scheme(false, false),
            PrependScheme::Never
        );
    }

    /// The rebuilt model carries each class's own BPE options, not the
    /// file's, even when the file sets every one differently. Pinned from
    /// transformers 5.15.1 / tokenizers 0.22.2 (`backend_tokenizer.model`):
    /// `Qwen2Tokenizer` has no dropout or unknown token, empty affixes, no
    /// `fuse_unk`, byte fallback or `ignore_merges`; `LlamaTokenizer` has no
    /// dropout, unknown token or affixes, `fuse_unk` and byte fallback, and no
    /// `ignore_merges`.
    #[test]
    fn class_rebuild_replaces_every_file_bpe_option() {
        for (pipeline, file_fuse_and_fallback, expected) in [
            (
                ClassPipeline::Qwen2 {
                    add_prefix_space: false,
                },
                true,
                json!({
                    "dropout": null, "unk_token": null,
                    "continuing_subword_prefix": "", "end_of_word_suffix": "",
                    "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                }),
            ),
            (
                ClassPipeline::Llama {
                    add_prefix_space: true,
                    legacy: true,
                },
                false,
                json!({
                    "dropout": null, "unk_token": null,
                    "continuing_subword_prefix": null, "end_of_word_suffix": null,
                    "fuse_unk": true, "byte_fallback": true, "ignore_merges": false,
                }),
            ),
        ] {
            let file = json!({
                "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
                "model": {
                    "type": "BPE", "dropout": 0.5, "unk_token": "<unk>",
                    "continuing_subword_prefix": "x", "end_of_word_suffix": "</w>",
                    "fuse_unk": file_fuse_and_fallback, "byte_fallback": file_fuse_and_fallback,
                    "ignore_merges": true,
                    "vocab": {"<unk>": 0, "a": 1, "b": 2, "xb": 3, "ab": 4, "axb": 5},
                    "merges": [["a", "xb"]],
                },
            });
            let mut raw: Tokenizer = file.to_string().parse().unwrap();
            pipeline.apply(&mut raw).unwrap();
            let model = serde_json::to_value(raw.get_model()).unwrap();
            for (option, value) in expected.as_object().unwrap() {
                assert_eq!(&model[option], value, "{pipeline:?} {option}");
            }
            assert_eq!(model["merges"], json!([["a", "xb"]]), "{pipeline:?}");
        }
    }

    /// Minimal vocabularies, applied directly:
    /// `{a, ##b, ab}` with merge `(a, ##b)` under prefix `##` loads raw
    /// (target `ab`), but each class rebuild needs `a##b`, one byte longer than
    /// the 3-byte longest token, which the pinned builder would write past its
    /// buffer. The rebuild must return a load error naming the target. The
    /// one-byte-token `{a, b, ab}` control fills the 2-byte buffer exactly and
    /// rebuilds.
    #[test]
    fn class_rebuild_checks_minimal_vocabulary_targets_without_unwinding() {
        let tokenizer = |vocab: Value, prefix: Option<&str>, merge: [&str; 2]| -> Tokenizer {
            json!({
                "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
                "model": {
                    "type": "BPE", "dropout": null, "unk_token": null,
                    "continuing_subword_prefix": prefix, "end_of_word_suffix": null,
                    "fuse_unk": false, "byte_fallback": false,
                    "vocab": vocab, "merges": [merge],
                },
            })
            .to_string()
            .parse()
            .unwrap()
        };
        for pipeline in [
            ClassPipeline::Qwen2 {
                add_prefix_space: false,
            },
            ClassPipeline::Llama {
                add_prefix_space: true,
                legacy: true,
            },
        ] {
            let mut affixed =
                tokenizer(json!({"a": 0, "##b": 1, "ab": 2}), Some("##"), ["a", "##b"]);
            let error = pipeline
                .apply(&mut affixed)
                .expect_err("the rebuilt target a##b is missing");
            assert!(
                error.to_string().contains("`a##b`"),
                "{pipeline:?}: {error}"
            );

            let mut one_byte = tokenizer(json!({"a": 0, "b": 1, "ab": 2}), None, ["a", "b"]);
            pipeline
                .apply(&mut one_byte)
                .unwrap_or_else(|error| panic!("{pipeline:?}: {error}"));
            assert_eq!(
                serde_json::to_value(one_byte.get_model()).unwrap()["merges"],
                json!([["a", "b"]]),
                "{pipeline:?}"
            );
        }
    }
}
