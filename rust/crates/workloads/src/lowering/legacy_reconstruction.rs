// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Text decoding at the trajectory WEKA preparation boundary.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

use crate::agentx::config::WekaConfig;
use crate::agentx::corpus::CorpusTokenSynth;
use crate::agentx::loader::{
    MainReconstructOptions, ReconstructedConversation, convert_trace_to_conversations,
};
use crate::agentx::trace::WekaTrace;
use aiperf_core::model::exchange::TextTokenizer;
use anyhow::{Result, anyhow};
use rayon::prelude::*;

/// Retain Python's replacement decoding for sampled byte-level token windows.
/// A true decoder failure invalidates that trace before any plan is published.
/// Each parallel trace owns its error latch without sharing mutable state.
/// Indexed collection preserves source order for the caller's error selection.
pub(super) fn reconstruct_traces(
    traces: &[(String, WekaTrace)],
    corpus: Arc<[u32]>,
    hash_base_seed: u64,
    tokenizer: Arc<dyn TextTokenizer>,
    cfg: &WekaConfig,
    opts: &MainReconstructOptions,
) -> Vec<Result<Vec<ReconstructedConversation>>> {
    traces
        .par_iter()
        .map(|(trace_id, trace)| {
            let decode_failed = Cell::new(false);
            let mut synth = CorpusTokenSynth::new(
                corpus.clone(),
                trace.block_size,
                hash_base_seed,
                trace_id,
                |tokens: &[u32]| match tokenizer.decode_lossy(tokens) {
                    Ok(text) => text,
                    Err(_) => {
                        // TokenSynth's callback is infallible. Keep only a local
                        // sentinel, then reject the whole conversion below; this
                        // empty value must never enter a published dataset.
                        decode_failed.set(true);
                        String::new()
                    }
                },
            );
            let result = convert_trace_to_conversations(
                trace_id,
                trace,
                &mut synth,
                &HashMap::new(),
                cfg,
                opts,
            );
            // Preserve a structural reconstruction error's existing diagnosis.
            let conversations = result.map_err(anyhow::Error::new)?;
            if decode_failed.get() {
                // Decoder diagnostics may contain token text. Keep that content
                // out of the error while the caller adds the source trace ID.
                return Err(anyhow!(
                    "tokenizer failed to decode a reconstructed WEKA segment"
                ));
            }
            Ok(conversations)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agentx::source_programs::{SourceInputCounts, compile_dataset};
    use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
    use aiperf_core::model::exchange::{TokenizerCountSource, TokenizerError, TokenizerResult};
    use aiperf_core::tokenizers::TiktokenTokenizer;

    fn trace() -> WekaTrace {
        WekaTrace::from_json_bytes(
            br#"{
            "id":"utf8-window", "models":["model"], "block_size":1,
            "hash_id_scope":"local", "requests":[
                {"t":0,"type":"n","model":"model","in":1,"out":1,"hash_ids":[1]},
                {"t":1,"type":"n","model":"model","in":2,"out":1,"hash_ids":[1,2]}
            ]
        }"#,
        )
        .unwrap()
    }

    #[test]
    fn malformed_utf8_window_survives_reconstruction_and_compilation() {
        let tokenizer = Arc::new(TiktokenTokenizer::builtin());
        // A byte-level token cut out of a multibyte code point is a valid ID
        // but cannot be decoded alone with the strict API.
        let token = tokenizer
            .encode("\u{10ffff}")
            .unwrap()
            .into_iter()
            .find(|id| tokenizer.decode(&[*id]).is_err())
            .expect("split UTF-8 token");
        let expected = tokenizer.decode_lossy(&[token]).unwrap();
        assert!(!expected.is_empty());
        assert!(expected.contains('\u{fffd}'));
        let traces = vec![("utf8-window".into(), trace())];
        let results = reconstruct_traces(
            &traces,
            vec![token].into(),
            42,
            tokenizer.clone(),
            &WekaConfig::default(),
            &MainReconstructOptions::default(),
        );
        let conversations = results.into_iter().next().unwrap().unwrap();
        assert_eq!(conversations.len(), 1);
        assert_eq!(
            conversations[0].turns[0].raw_messages[0].content.as_ref(),
            expected
        );
        let counts = TokenizerCountSource::new(tokenizer.as_ref());
        let dataset = compile_dataset(
            &conversations,
            true,
            true,
            CacheBustTarget::None,
            SourceInputCounts::Client(&counts),
        )
        .unwrap();
        let turns = &dataset.conversations()[0].turns;
        assert_eq!(
            turns[0].input_tokens,
            Some(tokenizer.encode(&expected).unwrap().len() as u64)
        );
        assert!(
            turns[1].input_tokens.unwrap() > turns[0].input_tokens.unwrap(),
            "the reconstructed prefix must survive into its continuation"
        );
    }

    #[test]
    fn genuine_decode_failure_rejects_trace_without_exposing_decoder_content() {
        struct BrokenDecoder;
        impl TextTokenizer for BrokenDecoder {
            fn encode(&self, _: &str) -> TokenizerResult<Vec<u32>> {
                Ok(vec![1])
            }
            fn decode(&self, _: &[u32]) -> TokenizerResult<String> {
                Err(TokenizerError::Decode("sensitive_decoder_content".into()))
            }
            fn bos_token_id(&self) -> Option<u32> {
                None
            }
            fn eos_token_id(&self) -> Option<u32> {
                None
            }
            fn name(&self) -> &str {
                "broken-decoder"
            }
        }
        let traces = vec![("utf8-window".into(), trace())];
        let results = reconstruct_traces(
            &traces,
            vec![1].into(),
            42,
            Arc::new(BrokenDecoder),
            &WekaConfig::default(),
            &MainReconstructOptions::default(),
        );
        let error = super::super::collect_legacy_reconstruction_results(
            traces.iter().map(|(id, _)| id),
            results,
        )
        .unwrap_err();
        let text = error.to_string();
        assert!(text.contains("trace utf8-window"), "{text}");
        assert!(text.contains("tokenizer failed to decode"), "{text}");
        assert!(!text.contains("sensitive_decoder_content"), "{text}");
    }
}
