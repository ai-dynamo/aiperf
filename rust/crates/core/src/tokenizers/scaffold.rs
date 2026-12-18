// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test scaffold tokenizers, available unconditionally for cross-crate tests.

use crate::model::exchange::{TextTokenizer, TokenizerError, TokenizerResult};
use serde_json::Value;

// Test scaffold helpers — available unconditionally for cross-crate tests.
pub struct ScalarOnlyTokenizer;

impl TextTokenizer for ScalarOnlyTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        Ok(text.bytes().map(u32::from).collect())
    }

    fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
        Err(TokenizerError::Decode(
            "decode is not used by this test".into(),
        ))
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "scalar-only"
    }
}

/// Test tokenizer that encodes to a fixed token run and refuses to decode.
///
/// Shared by the raw-token composition/generation tests that must never fall
/// back through a decode path.
pub struct NoDecodeTokenizer;

impl TextTokenizer for NoDecodeTokenizer {
    fn encode(&self, _text: &str) -> TokenizerResult<Vec<u32>> {
        Ok(vec![9, 10, 9, 11])
    }

    #[expect(
        clippy::panic,
        reason = "test double: decoding through it is the failure it exists to catch"
    )]
    fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
        panic!("raw-token composition must not decode")
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        Some(9)
    }

    fn vocab_size(&self) -> Option<u32> {
        Some(12)
    }

    fn name(&self) -> &str {
        "no-decode"
    }
}

/// Test tokenizer that panics on every use.
///
/// Guards the request path: requests carry only dataset-authored lengths, and
/// nothing between credit issue and the first request byte may tokenize,
/// render a chat template, or decode prompt text. Install it wherever a
/// request-path component holds a tokenizer handle; any call fails the test.
pub struct RequestPathTripwireTokenizer;

impl RequestPathTripwireTokenizer {
    #[expect(
        clippy::panic,
        reason = "test double: reaching it is the failure it exists to catch"
    )]
    fn tripped(operation: &str) -> ! {
        panic!("tokenizer {operation} reached on the pre-send request path")
    }
}

impl TextTokenizer for RequestPathTripwireTokenizer {
    fn encode(&self, _text: &str) -> TokenizerResult<Vec<u32>> {
        Self::tripped("encode")
    }

    fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
        Self::tripped("decode")
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "request-path-tripwire"
    }

    fn apply_chat_template(
        &self,
        _messages: &[Value],
        _add_generation_prompt: bool,
    ) -> TokenizerResult<Option<Vec<u32>>> {
        Self::tripped("apply_chat_template")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_tokenizer_default_batch_is_ordered_and_empty_safe() {
        let tokenizer = ScalarOnlyTokenizer;
        let texts = ["second", "first", "third value"];
        let expected = texts
            .iter()
            .map(|text| tokenizer.encode(text))
            .collect::<TokenizerResult<Vec<_>>>()
            .unwrap();

        assert_eq!(tokenizer.encode_batch(&texts).unwrap(), expected);
        assert_eq!(tokenizer.encode_batch(&[]).unwrap(), Vec::<Vec<u32>>::new());
    }
}
