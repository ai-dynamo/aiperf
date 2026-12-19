// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Synthetic workload generation for the walking skeleton.

use aiperf_core::dispatch::identity::{DuplicateCoordinate, IdentityKind, IdentityScope};
use aiperf_core::request_execution::dispatch::Request;

/// A synthetic workload: `num_requests` chat requests of approximately
/// `input_tokens` prompt length, each asking for `output_tokens` output.
#[derive(Clone, Debug)]
pub struct SkeletonWorkload {
    /// Number of requests to generate.
    pub num_requests: usize,
    /// Approximate prompt length in tokens.
    pub input_tokens: usize,
    /// Requested output length in tokens.
    pub output_tokens: usize,
    /// Number of turns per synthetic conversation.
    pub turns: usize,
    /// Optional delay before continuation turns, in milliseconds.
    pub think_time_ms: Option<u64>,
}

impl SkeletonWorkload {
    /// Derive one [`Request`] identity from its seeded logical coordinates.
    /// `occurrence` identifies the request within the supplied run/phase/lane
    /// scope, so issuance and completion order do not affect the result.
    ///
    /// The prompt contains `input_tokens` whitespace-separated words.
    ///
    /// # Errors
    ///
    /// Returns [`DuplicateCoordinate`] without a request when this scope's mint
    /// has already issued the same identity.
    pub fn make_request(
        &self,
        identity: &IdentityScope,
        occurrence: u64,
    ) -> Result<Request, DuplicateCoordinate> {
        let uuid = identity.mint.borrow_mut().mint(
            IdentityKind::Request,
            identity.coordinate("skeleton", 0, occurrence, 0, 0),
        )?;
        Ok(Request {
            uuid,
            input_length: self.input_tokens,
            max_output_tokens: self.output_tokens,
            prompt_text: Some(synthetic_prompt(self.input_tokens)),
            body: None,
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: true,
            x_correlation_id: None,
            is_final_turn: true,
            response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            image_count: None,
            num_choices: None,
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
            current_turn_boundary: None,
            asks_for_one_token: false,
        })
    }
}

/// The synthetic prompt: `input_tokens` whitespace-separated `lorem` words.
///
/// Rendered into one exactly-sized allocation, so a 1024-token prompt pays no
/// intermediate buffer.
fn synthetic_prompt(input_tokens: usize) -> String {
    if input_tokens == 0 {
        return String::new();
    }
    const WORD: &str = "lorem";
    // `n` words of `WORD` separated by `n - 1` single spaces.
    let mut prompt = String::with_capacity(
        input_tokens
            .saturating_mul(WORD.len())
            .saturating_add(input_tokens - 1),
    );
    prompt.push_str(WORD);
    for _ in 1..input_tokens {
        prompt.push(' ');
        prompt.push_str(WORD);
    }
    prompt
}

#[cfg(test)]
mod tests {
    use aiperf_core::dispatch::identity::{
        IdentityCoordinates, IdentityKind, IdentityScope, derive_uuid,
    };

    use super::{SkeletonWorkload, synthetic_prompt};

    fn workload() -> SkeletonWorkload {
        SkeletonWorkload {
            num_requests: 2,
            input_tokens: 3,
            output_tokens: 7,
            turns: 1,
            think_time_ms: None,
        }
    }

    #[test]
    fn requests_derive_uuidv8_identities_and_retain_authored_workload_fields() {
        let workload = workload();
        let identity = IdentityScope::local_declared("Skeleton");
        let first = workload
            .make_request(&identity, 0)
            .expect("the first coordinate is unclaimed");
        let second = workload
            .make_request(&identity, 1)
            .expect("the second coordinate is unclaimed");

        assert_ne!(first.uuid, second.uuid);
        for (occurrence, request) in [&first, &second].into_iter().enumerate() {
            let expected = derive_uuid(
                IdentityKind::Request,
                IdentityCoordinates {
                    seed: 0,
                    phase: "Skeleton",
                    template: "skeleton",
                    lane: 0,
                    lane_generation: 0,
                    occurrence: occurrence as u64,
                    session_position: 0,
                    attempt: 0,
                },
            );
            assert_eq!(request.uuid, expected);
            assert_eq!(request.uuid.get_version(), Some(uuid::Version::Custom));
            assert_eq!(request.uuid.get_variant(), uuid::Variant::RFC4122);
            assert_eq!(request.input_length, 3);
            assert_eq!(request.max_output_tokens, 7);
            assert_eq!(request.prompt_text.as_deref(), Some("lorem lorem lorem"));
            assert!(request.streaming);
            assert!(request.is_final_turn);
        }
    }

    #[test]
    fn independently_replayed_coordinates_reproduce_the_request_sequence() {
        fn sequence(seed: u64) -> Vec<uuid::Uuid> {
            let workload = workload();
            let identity = IdentityScope {
                seed,
                ..IdentityScope::local_declared("Skeleton")
            };
            (0..2)
                .map(|occurrence| {
                    workload
                        .make_request(&identity, occurrence)
                        .expect("each coordinate is unclaimed")
                        .uuid
                })
                .collect()
        }

        assert_eq!(sequence(42), sequence(42));
        assert_ne!(sequence(42), sequence(43));
    }

    #[test]
    fn a_repeated_coordinate_fails_closed() {
        let workload = workload();
        let identity = IdentityScope::local_declared("Skeleton");
        let first = workload
            .make_request(&identity, 7)
            .expect("the first claim succeeds");
        let error = workload
            .make_request(&identity, 7)
            .expect_err("a repeated coordinate must not issue a duplicate request");

        assert_eq!(error.id, first.uuid);
        assert_eq!(identity.mint.borrow().len(), 1);
    }

    #[test]
    fn synthetic_prompt_matches_the_joined_words_it_replaced() {
        for tokens in [0usize, 1, 2, 3, 17, 1024] {
            assert_eq!(
                synthetic_prompt(tokens),
                vec!["lorem"; tokens].join(" "),
                "tokens={tokens}"
            );
        }
    }

    #[test]
    fn synthetic_prompt_allocates_its_exact_length() {
        let prompt = synthetic_prompt(1024);
        // 1024 five-byte words and 1023 single-space separators.
        assert_eq!(prompt.len(), 1024 * 5 + 1023);
        assert_eq!(prompt.capacity(), prompt.len());
    }
}
