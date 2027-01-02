// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ollama endpoint dialects.

use serde_json::Value;

use crate::endpoints::models::ExtractedPayload;

mod chat;
mod embed;
mod embeddings;
mod generate;

pub use chat::OllamaChatFactory;
pub use embed::OllamaEmbedFactory;
pub use embeddings::OllamaEmbeddingsFactory;
pub use generate::OllamaGenerateFactory;

#[derive(Clone, Copy)]
enum DialectInput {
    Prompt,
    Messages,
}

/// Extract only the dialect-owned text and image fields from the final body.
/// Image payloads themselves are never tokenizable text.
fn extract_payload_inputs(body: &Value, input: DialectInput) -> ExtractedPayload {
    let field = match input {
        DialectInput::Prompt => "prompt",
        DialectInput::Messages => "messages",
    };
    let mut extracted = crate::endpoints::extraction::extract_payload_field(body, field);
    let Some(object) = body.as_object() else {
        return extracted;
    };
    if matches!(input, DialectInput::Prompt)
        && let Some(system) = object
            .get("system")
            .and_then(Value::as_str)
            .filter(|system| !system.is_empty())
    {
        extracted.texts.insert(0, system.to_owned());
    }

    let mut image_count = 0_u32;
    let mut owns_image_count = true;
    match input {
        DialectInput::Prompt => {
            owns_image_count = accumulate_images(object.get("images"), &mut image_count);
        }
        DialectInput::Messages => match object.get("messages") {
            None => {}
            Some(Value::Array(messages)) => {
                for message in messages {
                    let Some(message) = message.as_object() else {
                        owns_image_count = false;
                        continue;
                    };
                    owns_image_count &= accumulate_images(message.get("images"), &mut image_count);
                }
            }
            Some(_) => owns_image_count = false,
        },
    }
    if owns_image_count {
        extracted.image_count = extracted.image_count.saturating_add(image_count);
    } else {
        // Unknown native image coverage must not leak a partial count to
        // consumers that use a positive image_count without checking ownership.
        extracted.image_count = 0;
    }
    extracted.owns_image_count = owns_image_count;
    extracted
}

/// Add non-empty native image strings, returning whether the field had a shape
/// the extractor could inspect exhaustively.
fn accumulate_images(images: Option<&Value>, count: &mut u32) -> bool {
    let Some(images) = images else {
        return true;
    };
    let Some(images) = images.as_array() else {
        return false;
    };
    let mut known = true;
    for image in images {
        match image.as_str() {
            Some(image) if !image.is_empty() => *count = count.saturating_add(1),
            Some(_) => {}
            None => known = false,
        }
    }
    known
}

#[cfg(test)]
mod embedding_tests {
    use serde_json::{Map, Value, json};

    use super::*;
    use crate::endpoints::config::{EffectiveEndpointConfig, RawEndpointConfig};
    use crate::endpoints::models::{Media, ResponseData, ServerResponse, Turn};
    use crate::endpoints::registry::{EndpointFactory, PreparedRequest, ReadinessPolicy};
    use crate::model::exchange::credit::CreditPhase;

    fn text_turn(parts: &[&str]) -> Turn {
        Turn {
            role: Some("user".into()),
            texts: vec![Media::new(
                parts.iter().map(ToString::to_string).collect::<Vec<_>>(),
            )],
            ..Turn::default()
        }
    }

    fn request<'a>(turns: &'a [Turn]) -> PreparedRequest<'a> {
        PreparedRequest::new(
            "nomic-embed-text",
            turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        )
    }

    fn render(plan: crate::segment_store::body_plan::BodyPlan) -> Value {
        serde_json::from_slice(&plan.materialize_standalone().unwrap()).unwrap()
    }

    fn effective_config(
        factory: &dyn EndpointFactory,
        raw: RawEndpointConfig,
    ) -> EffectiveEndpointConfig {
        EffectiveEndpointConfig::from_validated(raw, factory.descriptor())
    }

    #[test]
    fn ollama_embed_preserves_every_text_part_and_turn_extras_win() {
        let raw = RawEndpointConfig {
            api_key: Some("secret".into()),
            extra: Some(Map::from_iter([
                ("keep_alive".into(), json!("5m")),
                ("truncate".into(), json!(true)),
            ])),
            ..RawEndpointConfig::default()
        };
        let endpoint = OllamaEmbedFactory
            .prepare(effective_config(&OllamaEmbedFactory, raw))
            .unwrap();
        let mut turn = text_turn(&["first", "", "second"]);
        turn.model = Some("turn-model".into());
        turn.extra_body = Some(Map::from_iter([("truncate".into(), json!(false))]));
        let turns = [turn];

        assert_eq!(endpoint.descriptor().id, "ollama_embed");
        assert_eq!(endpoint.descriptor().endpoint_path, Some("/api/embed"));
        assert_eq!(
            endpoint.headers().get("Authorization"),
            Some(&"Bearer secret".into())
        );
        assert_eq!(
            render(endpoint.format_payload(&request(&turns)).unwrap()),
            json!({
                "model": "turn-model",
                "input": ["first", "", "second"],
                "keep_alive": "5m",
                "truncate": false,
            })
        );
    }

    #[test]
    fn ollama_embedding_input_extraction_uses_final_payload_overrides() {
        let embed = OllamaEmbedFactory
            .prepare(effective_config(
                &OllamaEmbedFactory,
                RawEndpointConfig {
                    extra: Some(Map::from_iter([("input".into(), json!(["replacement"]))])),
                    ..RawEndpointConfig::default()
                },
            ))
            .unwrap();
        let embed_turns = [text_turn(&["authored"])];
        let embed_body = render(embed.format_payload(&request(&embed_turns)).unwrap());
        assert_eq!(
            embed.extract_payload_inputs(&embed_body).texts,
            vec!["replacement"]
        );

        let embeddings = OllamaEmbeddingsFactory
            .prepare(effective_config(
                &OllamaEmbeddingsFactory,
                RawEndpointConfig {
                    extra: Some(Map::from_iter([("prompt".into(), json!("replacement"))])),
                    ..RawEndpointConfig::default()
                },
            ))
            .unwrap();
        let embeddings_turns = [text_turn(&["authored"])];
        let embeddings_body = render(
            embeddings
                .format_payload(&request(&embeddings_turns))
                .unwrap(),
        );
        assert_eq!(
            embeddings.extract_payload_inputs(&embeddings_body).texts,
            vec!["replacement"]
        );
    }

    #[test]
    fn ollama_embed_lowers_every_returned_vector() {
        let endpoint = OllamaEmbedFactory
            .prepare(effective_config(
                &OllamaEmbedFactory,
                RawEndpointConfig::default(),
            ))
            .unwrap();
        let response =
            ServerResponse::from_json(17, json!({"embeddings": [[0.25, -0.5], [0.75, 0.0]]}));

        let parsed = endpoint.parse_response(&response).unwrap().unwrap();
        assert_eq!(
            parsed.data,
            Some(ResponseData::Embeddings {
                embeddings: vec![vec![0.25, -0.5].into(), vec![0.75, 0.0].into()],
            })
        );
    }

    #[test]
    fn ollama_embed_rejects_malformed_embeddings_responses() {
        let endpoint = OllamaEmbedFactory
            .prepare(effective_config(
                &OllamaEmbedFactory,
                RawEndpointConfig::default(),
            ))
            .unwrap();

        for payload in [
            json!(null),
            json!({}),
            json!({"embeddings": ["bad"]}),
            json!({"embeddings": [[null]]}),
        ] {
            assert!(
                endpoint
                    .parse_response(&ServerResponse::from_json(17, payload))
                    .is_err()
            );
        }
    }

    #[test]
    fn ollama_embed_accepts_an_empty_embedding_batch() {
        let endpoint = OllamaEmbedFactory
            .prepare(effective_config(
                &OllamaEmbedFactory,
                RawEndpointConfig::default(),
            ))
            .unwrap();

        let parsed = endpoint
            .parse_response(&ServerResponse::from_json(17, json!({"embeddings": []})))
            .unwrap()
            .unwrap();
        assert_eq!(
            parsed.data,
            Some(ResponseData::Embeddings {
                embeddings: Vec::new(),
            })
        );
    }

    #[test]
    fn ollama_embeddings_concatenates_text_parts_without_a_separator() {
        let raw = RawEndpointConfig {
            extra: Some(Map::from_iter([("keep_alive".into(), json!("0"))])),
            ..RawEndpointConfig::default()
        };
        let endpoint = OllamaEmbeddingsFactory
            .prepare(effective_config(&OllamaEmbeddingsFactory, raw))
            .unwrap();
        let mut turn = text_turn(&["first", "", "second"]);
        turn.model = Some("turn-model".into());
        let turns = [turn];

        assert_eq!(endpoint.descriptor().id, "ollama_embeddings");
        assert_eq!(endpoint.descriptor().endpoint_path, Some("/api/embeddings"));
        assert_eq!(
            render(endpoint.format_payload(&request(&turns)).unwrap()),
            json!({
                "model": "turn-model",
                "prompt": "firstsecond",
                "keep_alive": "0",
            })
        );
        assert!(matches!(
            endpoint.readiness_policy("nomic-embed-text").unwrap(),
            ReadinessPolicy::Request(ref request) if request.path == "/"
        ));
    }

    #[test]
    fn ollama_embeddings_wraps_its_single_vector_and_rejects_wrong_shapes() {
        let endpoint = OllamaEmbeddingsFactory
            .prepare(effective_config(
                &OllamaEmbeddingsFactory,
                RawEndpointConfig::default(),
            ))
            .unwrap();
        let parsed = endpoint
            .parse_response(&ServerResponse::from_json(
                23,
                json!({"embedding": [1.0, -2.0]}),
            ))
            .unwrap()
            .unwrap();
        assert_eq!(
            parsed.data,
            Some(ResponseData::Embeddings {
                embeddings: vec![vec![1.0, -2.0].into()],
            })
        );
        for payload in [
            json!(null),
            json!({}),
            json!({"embedding": "bad"}),
            json!({"embedding": [null]}),
        ] {
            assert!(
                endpoint
                    .parse_response(&ServerResponse::from_json(23, payload))
                    .is_err()
            );
        }
    }

    #[test]
    fn ollama_embeddings_accepts_an_empty_embedding() {
        let endpoint = OllamaEmbeddingsFactory
            .prepare(effective_config(
                &OllamaEmbeddingsFactory,
                RawEndpointConfig::default(),
            ))
            .unwrap();

        let parsed = endpoint
            .parse_response(&ServerResponse::from_json(23, json!({"embedding": []})))
            .unwrap()
            .unwrap();
        assert_eq!(
            parsed.data,
            Some(ResponseData::Embeddings {
                embeddings: vec![Vec::new().into()],
            })
        );
    }
}
