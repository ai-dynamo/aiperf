// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cold, held-only adaptation of proven current messages for explicit typed consumers.

use aiperf_core::endpoints::registry::GraphInputConsumption;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use serde_json::Value;
use {
    aiperf_core::endpoints::models::EndpointError, aiperf_core::endpoints::models::EndpointResult,
    aiperf_core::endpoints::models::Media, aiperf_core::endpoints::models::Turn,
};

fn refusal(message: &str) -> EndpointError {
    EndpointError::InvalidRequest(format!("graph current media: {message}"))
}

fn validate_base64(encoded: &str) -> EndpointResult<()> {
    if encoded.is_empty() || STANDARD.decode(encoded).is_err() {
        return Err(refusal("demanded inline media has invalid or empty base64"));
    }
    Ok(())
}

/// The same successful projection establishes NIM's text authority at cold
/// guard preparation and at formatter selection; malformed media never exempts.
pub(super) fn has_images(turn: &Turn) -> bool {
    !turn.images.is_empty()
}

pub(super) fn project(wires: &[Bytes], consumption: GraphInputConsumption) -> EndpointResult<Turn> {
    let first_image_text = consumption == GraphInputConsumption::FirstImageAndText;
    let all_images = matches!(
        consumption,
        GraphInputConsumption::AllImages
            | GraphInputConsumption::AllImagesCurrentTexts
            | GraphInputConsumption::AllImagesLogicalText
    );
    let all_current_texts = consumption == GraphInputConsumption::AllImagesCurrentTexts;
    let wants_image = first_image_text || all_images;
    let mut invalid_current_text = false;
    let mut turn = Turn::default();
    for wire in wires {
        let message: Value = serde_json::from_slice(wire)
            .map_err(|_| refusal("current message is not a JSON object"))?;
        let message = message
            .as_object()
            .ok_or_else(|| refusal("current message is not a JSON object"))?;
        let parts = match message.get("content") {
            None | Some(Value::Null) => continue,
            Some(Value::String(text)) => {
                if (first_image_text && turn.texts.is_empty()) || all_current_texts {
                    turn.texts.push(Media::new(vec![text.clone()]));
                }
                if first_image_text && !turn.images.is_empty() && !turn.texts.is_empty() {
                    return Ok(turn);
                }
                continue;
            }
            Some(Value::Array(parts)) => parts,
            _ if !consumption.requires_current_input() => continue,
            _ => return Err(refusal("unsupported current message content shape")),
        };
        for part in parts {
            match part.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if (first_image_text && turn.texts.is_empty()) || all_current_texts {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            turn.texts.push(Media::new(vec![text.to_owned()]));
                        } else if all_current_texts {
                            // NIM consumes these fragments only when images exist.
                            // A text-only additive delta keeps ordinary logical text.
                            invalid_current_text = true;
                        } else {
                            return Err(refusal("current text part requires string text"));
                        }
                    }
                }
                Some("input_audio") => {
                    if !wants_image && turn.audios.is_empty() {
                        let audio = part
                            .get("input_audio")
                            .ok_or_else(|| refusal("current audio part requires input_audio"))?;
                        if audio.get("format").and_then(Value::as_str) != Some("wav") {
                            return Err(refusal("only held current WAV audio is supported"));
                        }
                        let data = audio
                            .get("data")
                            .and_then(Value::as_str)
                            .ok_or_else(|| refusal("current WAV requires bare base64 data"))?;
                        validate_base64(data)?;
                        turn.audios.push(Media::new(vec![format!("wav,{data}")]));
                    }
                }
                Some("image_url") => {
                    if wants_image && (all_images || turn.images.is_empty()) {
                        let image = part
                            .get("image_url")
                            .and_then(Value::as_object)
                            .ok_or_else(|| {
                                refusal("current image_url requires an object with a string url")
                            })?;
                        let reference = image.get("url");
                        if reference.is_none_or(|url| url.as_str() == Some(""))
                            && image
                                .get("uuid")
                                .and_then(Value::as_str)
                                .is_some_and(|uuid| !uuid.is_empty())
                        {
                            return Err(refusal(
                                "current image UUID-only reference cannot supply held PNG bytes",
                            ));
                        }
                        let url = reference
                            .and_then(Value::as_str)
                            .ok_or_else(|| refusal("current image_url requires a string url"))?;
                        let data = url.strip_prefix("data:image/png;base64,")
                            .ok_or_else(|| refusal("only held current PNG data URIs are supported; URL and path acquisition is unavailable"))?;
                        validate_base64(data)?;
                        turn.images.push(Media::new(vec![url.to_owned()]));
                    }
                }
                _ if !consumption.requires_current_input() => {}
                _ => {
                    return Err(refusal(
                        "unsupported current content part for the selected typed consumer",
                    ));
                }
            }
            // First-reference consumers never inspect their unconsumed tail.
            // All-image consumers must validate every selected reference.
            if (!wants_image && !turn.audios.is_empty())
                || (first_image_text && !turn.images.is_empty() && !turn.texts.is_empty())
            {
                return Ok(turn);
            }
        }
    }
    if all_current_texts {
        if turn.images.is_empty() {
            turn.texts.clear();
        } else if invalid_current_text {
            return Err(refusal("current text part requires string text"));
        }
    }
    Ok(turn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn wire(value: Value) -> Bytes {
        Bytes::from(serde_json::to_vec(&value).unwrap())
    }

    #[test]
    fn ordered_current_audio_uses_first_reference_and_existing_framing() {
        let current = wire(json!({"role":"assistant","content":[
            {"type":"text","text":"not a boundary heuristic"},
            {"type":"input_audio","input_audio":{"data":"QQ==","format":"wav"}},
            {"type":"input_audio","input_audio":{"data":"bad","format":"mp3"}}
        ]}));
        let turn = project(&[current], GraphInputConsumption::FirstAudio).unwrap();
        assert_eq!(turn.audios, [Media::new(vec!["wav,QQ==".into()])]);
        assert!(turn.texts.is_empty() && turn.images.is_empty());
    }

    #[test]
    fn image_edit_uses_first_current_text_and_first_current_png() {
        let current = [
            wire(json!({"role":"system","content":"exact current authored text"})),
            wire(json!({"role":"user","content":[
                {"type":"image_url","image_url":{"url":"data:image/png;base64,QQ=="}},
                {"type":"text","text":"not first"},
                {"type":"image_url","image_url":{"url":"https://must-not-fetch.invalid/b.png"}}
            ]})),
        ];
        let turn = project(&current, GraphInputConsumption::FirstImageAndText).unwrap();
        assert_eq!(
            turn.texts,
            [Media::new(vec!["exact current authored text".into()])]
        );
        assert_eq!(
            turn.images,
            [Media::new(vec!["data:image/png;base64,QQ==".into()])]
        );
        assert!(turn.audios.is_empty());
    }

    #[test]
    fn empty_and_text_only_current_scopes_do_not_invent_media() {
        for current in [
            vec![],
            vec![wire(json!({"role":"user","content":"text only"}))],
        ] {
            for consumer in [
                GraphInputConsumption::FirstAudio,
                GraphInputConsumption::FirstImageAndText,
            ] {
                let turn = project(&current, consumer).unwrap();
                assert!(turn.audios.is_empty() && turn.images.is_empty());
            }
        }
    }

    #[test]
    fn all_current_images_preserve_order_duplicates_and_fragment_authority() {
        let a = "data:image/png;base64,QQ==";
        let b = "data:image/png;base64,Qg==";
        let wires = [
            wire(json!({"role":"system","content":"first"})),
            wire(json!({"role":"assistant","content":[
                {"type":"image_url","image_url":{"url":b}},
                {"type":"text","text":""},
                {"type":"image_url","image_url":{"url":a}},
                {"type":"text","text":"last"},
                {"type":"image_url","image_url":{"url":b}}
            ]})),
        ];
        for consumer in [
            GraphInputConsumption::AllImages,
            GraphInputConsumption::AllImagesCurrentTexts,
            GraphInputConsumption::AllImagesLogicalText,
        ] {
            let turn = project(&wires, consumer).unwrap();
            assert_eq!(
                turn.images
                    .iter()
                    .flat_map(|media| &media.contents)
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                [b, a, b]
            );
            assert!(has_images(&turn));
            if consumer == GraphInputConsumption::AllImagesCurrentTexts {
                assert_eq!(
                    turn.texts,
                    [
                        Media::new(vec!["first".into()]),
                        Media::new(vec!["".into()]),
                        Media::new(vec!["last".into()])
                    ]
                );
            } else {
                assert!(turn.texts.is_empty());
            }
            assert!(turn.audios.is_empty());
        }
    }

    #[test]
    fn additive_projection_ignores_unconsumed_shapes_and_keeps_no_image_absence() {
        let wires = [wire(json!({"content":[
            {"type":"text","text":42}, {"type":"video_url","video_url":"unconsumed"},
            {"type":"input_audio","input_audio":{"format":"mp3","data":"invalid"}}
        ]}))];
        for consumer in [
            GraphInputConsumption::AllImagesCurrentTexts,
            GraphInputConsumption::AllImagesLogicalText,
        ] {
            let turn = project(&wires, consumer).unwrap();
            assert!(!has_images(&turn));
            assert!(turn.texts.is_empty() && turn.audios.is_empty());
        }
        let wire = wire(json!({"content":[
            {"type":"text","text":42},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,QQ=="}}
        ]}));
        assert!(
            project(
                std::slice::from_ref(&wire),
                GraphInputConsumption::AllImagesCurrentTexts
            )
            .is_err()
        );
        assert!(project(&[wire], GraphInputConsumption::AllImagesLogicalText).is_ok());
    }

    #[test]
    fn all_image_consumers_validate_later_references_without_disclosure() {
        for image in [
            json!({"url":"https://secret.invalid/a.png"}),
            json!({"url":"/private/secret.png"}),
            json!({"url":"data:image/jpeg;base64,QQ=="}),
            json!({"url":"data:image/png;base64,bad!"}),
            json!({"uuid":"secret-cache-id"}),
        ] {
            let wires = [wire(json!({"content":[
                {"type":"text","text":"first"},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,QQ=="}},
                {"type":"image_url","image_url":image}
            ]}))];
            assert!(project(&wires, GraphInputConsumption::FirstImageAndText).is_ok());
            for consumer in [
                GraphInputConsumption::AllImages,
                GraphInputConsumption::AllImagesCurrentTexts,
                GraphInputConsumption::AllImagesLogicalText,
            ] {
                let error = project(&wires, consumer).unwrap_err().to_string();
                for secret in ["private", "secret", "bad!", "QQ=="] {
                    assert!(!error.contains(secret), "{error}");
                }
            }
        }
    }

    #[test]
    fn demanded_bad_inline_path_url_uuid_and_unknown_shapes_refuse_without_disclosure() {
        for part in [
            json!({"type":"input_audio","input_audio":{"data":"/private/secret.wav","format":"wav"}}),
            json!({"type":"input_audio","input_audio":{"data":"https://secret.invalid/a","format":"wav"}}),
            json!({"type":"input_audio","input_audio":{"data":"data:audio/wav;base64,QQ==","format":"wav"}}),
            json!({"type":"input_audio","input_audio":{"data":"QQ==","format":"mp3"}}),
            json!({"type":"input_audio","input_audio":{"data":"","format":"wav"}}),
            json!({"type":"image_url","image_url":{"url":"/private/secret.png"}}),
            json!({"type":"image_url","image_url":{"url":"https://secret.invalid/a.png"}}),
            json!({"type":"image_url","image_url":{"uuid":"secret-cache-id"}}),
            json!({"type":"image_url","image_url":{"url":"data:image/png;base64,bad!"}}),
            json!({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,QQ=="}}),
            json!({"type":"unknown-secret-kind"}),
        ] {
            let consumer = if part["type"] == "input_audio" {
                GraphInputConsumption::FirstAudio
            } else {
                GraphInputConsumption::FirstImageAndText
            };
            let error = project(&[wire(json!({"content":[part]}))], consumer)
                .unwrap_err()
                .to_string();
            assert!(error.contains("graph current media:"));
            for secret in ["private", "secret", "QQ==", "bad!"] {
                assert!(!error.contains(secret), "{error}");
            }
        }
        for (image, expected) in [
            (json!({"uuid":"secret-cache-id"}), "UUID-only reference"),
            (
                json!({"url":"","uuid":"secret-cache-id"}),
                "UUID-only reference",
            ),
            (json!({}), "requires a string url"),
            (json!({"url":null}), "requires a string url"),
            (
                json!({"url":42,"uuid":"secret-cache-id"}),
                "requires a string url",
            ),
            (
                json!("secret-malformed-image"),
                "requires an object with a string url",
            ),
        ] {
            let error = project(
                &[wire(
                    json!({"content":[{"type":"image_url","image_url":image}]}),
                )],
                GraphInputConsumption::FirstImageAndText,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "{error}");
            assert!(!error.contains("secret"), "{error}");
        }
    }
}
