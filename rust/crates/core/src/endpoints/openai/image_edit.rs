// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::endpoints::contract::{
    first_text, prepared_effective_model, prepared_require_last_turn,
};

/// OpenAI-compatible multipart image edit endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct ImageEditEndpoint;

static IMAGE_EDIT_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "image_edit",
        aliases: &[],
        description: "OpenAI-compatible image edit API",
        endpoint_path: Some("/v1/images/edits"),
        streaming_path: None,
        supports_streaming: false,
        produces_tokens: false,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: true,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Image,
        ],
        output_modalities: &[crate::endpoints::Modality::Image],
        metrics_title: "Image Edit Metrics",
        service_kind: "image_edit",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl Endpoint for ImageEditEndpoint {
    fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan> {
        format_legacy_payload(self, request_info)
    }

    fn readiness_policy(
        &self,
        config: &EndpointConfig,
        model: &str,
    ) -> EndpointResult<ReadinessPolicy> {
        chat_fallback_readiness_policy(
            config,
            model,
            self.format_headers(config)?,
            self.descriptor().id,
        )
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_image_response(response, false)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        let mut extracted = extract_inputs(body, &self.part_types());
        // Count the formatter's reference image before transport turns this
        // envelope into multipart bytes, which cannot be decoded as JSON later.
        let file = body
            .get("image")
            .and_then(|image| image.get("b64_data"))
            .and_then(Value::as_str)
            .is_some_and(|data| !data.is_empty());
        let url = body
            .get("url")
            .and_then(Value::as_str)
            .is_some_and(|url| !url.is_empty());
        if file || url {
            extracted.image_count = u32::from(file) + u32::from(url);
            extracted.owns_image_count = true;
        }
        extracted
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &IMAGE_EDIT_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for ImageEditEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &IMAGE_EDIT_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "ImageEditEndpoint",
    },
    descriptor: &IMAGE_EDIT_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::ImageEdit),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            ImageEditEndpoint,
            crate::endpoints::EndpointType::ImageEdit
        )
    ),
});

impl PreparedEndpointBehavior for ImageEditEndpoint {
    fn graph_input_consumption(&self) -> Option<crate::endpoints::registry::GraphInputConsumption> {
        Some(crate::endpoints::registry::GraphInputConsumption::FirstImageAndText)
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        let turn =
            prepared_require_last_turn(request, "Image edit endpoint requires at least one turn")?;
        let prompt = first_text(turn).ok_or_else(|| {
            EndpointError::InvalidRequest("Image edit endpoint requires a text prompt".into())
        })?;
        let image = turn
            .images
            .first()
            .and_then(|image| image.contents.first())
            .ok_or_else(|| {
                EndpointError::InvalidRequest(
                    "Image edit endpoint requires a reference image in turn.images[0]".into(),
                )
            })?;
        if image.is_empty() {
            return Err(EndpointError::InvalidRequest(
                "reference image content is empty".into(),
            ));
        }
        // Take the map out of the `json!` value rather than cloning it; the
        // shape is an object by construction and the clone copied every field
        // of the body on each dispatch.
        let built = json!({
            "prompt": prompt,
            "model": prepared_effective_model(request, turn),
            "response_format": "b64_json",
            "n": 1
        });
        let mut payload = crate::endpoints::contract::object_literal(built);
        if is_http_reference(image) {
            payload.insert("url".into(), Value::String(image.clone()));
        } else {
            payload.insert("image".into(), build_image_file_field(image)?);
        }
        // The turn's mask replaces the config mask, including `null`. Track
        // which source supplied the effective value so the merge below warns
        // only about a mask that is actually ignored.
        let turn_mask = turn.extra_body.as_ref().and_then(|extra| extra.get("mask"));
        let config_mask = config.extra.as_ref().and_then(|extra| extra.get("mask"));
        let (mask, mask_source) = match turn_mask {
            Some(mask) => (Some(mask), Some(ImageEditExtraSource::TurnExtraBody)),
            None => (
                config_mask,
                config_mask.map(|_| ImageEditExtraSource::ConfigExtraInputs),
            ),
        };
        if let Some(mask) = mask.filter(|mask| !mask.is_null()) {
            if !mask
                .get("b64_data")
                .and_then(Value::as_str)
                .is_some_and(|data| !data.is_empty())
            {
                return Err(EndpointError::InvalidRequest(
                    "image edit mask must be a file descriptor with non-empty string b64_data"
                        .into(),
                ));
            }
            // Keep the descriptor JSON-safe; transport validates base64 and
            // multipart headers before emitting its decoded file bytes.
            payload.insert("mask".into(), mask.clone());
        }
        merge_image_edit_extra(
            &mut payload,
            config.extra.as_ref(),
            ImageEditExtraSource::ConfigExtraInputs,
            mask_source,
        );
        merge_image_edit_extra(
            &mut payload,
            turn.extra_body.as_ref(),
            ImageEditExtraSource::TurnExtraBody,
            mask_source,
        );
        Ok(BodyPlan::from_object(&payload)?)
    }
}

/// Whether a reference image names an HTTP(S) resource instead of inline data.
///
/// `image` is routinely a raw base64 payload or `data:` URL of hundreds of KB to
/// several MB, so the scheme test must not build a lowercased copy of it: the
/// prefix is compared in place, ASCII-case-insensitively, exactly as
/// `to_ascii_lowercase().starts_with(scheme)` would.
fn is_http_reference(image: &str) -> bool {
    ["http://", "https://"].iter().any(|scheme| {
        image.len() >= scheme.len()
            && image.as_bytes()[..scheme.len()].eq_ignore_ascii_case(scheme.as_bytes())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_image_edit_counts_the_formatted_reference_before_multipart() {
        let endpoint = crate::endpoints::EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &crate::registry::EndpointId::new("image_edit").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        for image in [
            "data:image/png;base64,iVBORw0KGgo=",
            "https://example.invalid/reference.png",
        ] {
            let turns = [Turn {
                texts: vec![Media::new(vec!["edit this image".into()])],
                images: vec![Media::new(vec![image.into()])],
                ..Turn::default()
            }];
            let request = PreparedRequest::new(
                "model",
                &turns,
                None,
                None,
                CreditPhase::Profiling,
                None,
                None,
                None,
            );
            let plan = endpoint.format_payload(&request).unwrap();
            let body: Value =
                serde_json::from_slice(&plan.materialize_standalone().unwrap()).unwrap();
            let extracted = endpoint.extract_payload_inputs(&body);
            assert!(extracted.owns_image_count);
            assert_eq!(extracted.image_count, 1);
            assert_eq!(extracted.texts, ["edit this image"]);
            assert_eq!(
                endpoint
                    .compile_body_program(&request)
                    .unwrap()
                    .image_count(endpoint.as_ref()),
                Some(1)
            );
        }
    }

    fn reference_payload(image: &str) -> Value {
        let endpoint = crate::endpoints::EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &crate::registry::EndpointId::new("image_edit").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let turns = [Turn {
            texts: vec![Media::new(vec!["edit this image".into()])],
            images: vec![Media::new(vec![image.into()])],
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "model",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        serde_json::from_slice(
            &endpoint
                .format_payload(&request)
                .unwrap()
                .materialize_standalone()
                .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn image_edit_reference_scheme_test_is_case_insensitive_and_emits_the_original_text() {
        for url in [
            "http://example.invalid/reference.png",
            "https://example.invalid/reference.png",
            "HTTP://example.invalid/reference.png",
            "HtTpS://example.invalid/reference.png",
        ] {
            assert!(is_http_reference(url), "{url}");
            let body = reference_payload(url);
            assert_eq!(body["url"], url, "{url}");
            assert!(body.get("image").is_none(), "{url}");
        }
        // A `data:` URL and a bare base64 payload are inline data, not a URL.
        for inline in ["data:image/png;base64,iVBORw0KGgo=", "iVBORw0KGgo="] {
            assert!(!is_http_reference(inline), "{inline}");
            let body = reference_payload(inline);
            assert!(body.get("url").is_none(), "{inline}");
            assert!(body["image"]["b64_data"].is_string(), "{inline}");
        }
    }

    #[test]
    fn image_edit_reference_scheme_test_rejects_near_miss_prefixes() {
        for near in [
            "http:/example.invalid",
            "https:example.invalid",
            "httpx://a",
            "http://",
            "https://",
            "HTTP:/",
            "",
            "h",
            "ftp://example.invalid",
            "xhttp://example.invalid",
        ] {
            let expected = near == "http://" || near == "https://";
            assert_eq!(is_http_reference(near), expected, "{near}");
        }
    }

    fn mask_payload(
        config_mask: Option<Value>,
        turn_mask: Option<Value>,
    ) -> EndpointResult<Vec<u8>> {
        let endpoint = crate::endpoints::EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &crate::registry::EndpointId::new("image_edit").unwrap(),
                RawEndpointConfig {
                    extra: config_mask.map(|mask| Map::from_iter([("mask".into(), mask)])),
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let turns = [Turn {
            texts: vec![Media::new(vec!["edit this image".into()])],
            images: vec![Media::new(vec![
                "data:image/png;base64,iVBORw0KGgo=".into(),
            ])],
            extra_body: turn_mask.map(|mask| Map::from_iter([("mask".into(), mask)])),
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "model",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        Ok(endpoint
            .format_payload(&request)?
            .materialize_standalone()
            .unwrap()
            .to_vec())
    }

    #[test]
    fn image_edit_mask_preserves_descriptor_and_turn_precedence_deterministically() {
        let config =
            json!({"b64_data":"AQID", "filename":"config.png", "content_type":"image/png"});
        let turn = json!({"b64_data":"BAUG", "filename":"turn.png", "content_type":"image/png"});
        for (config_mask, turn_mask, expected) in [
            (Some(config.clone()), None, config.clone()),
            (None, Some(turn.clone()), turn.clone()),
            (Some(config.clone()), Some(turn.clone()), turn.clone()),
            // Only the effective value is validated, like other merged extras.
            (Some(json!("not a descriptor")), Some(turn.clone()), turn),
        ] {
            let bytes = mask_payload(config_mask.clone(), turn_mask.clone()).unwrap();
            assert_eq!(bytes, mask_payload(config_mask, turn_mask).unwrap());
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["mask"], expected);
            assert_eq!(body["image"]["b64_data"], "iVBORw0KGgo=");
            assert_eq!(body["prompt"], "edit this image");
        }
    }

    #[test]
    fn image_edit_absent_or_null_mask_emits_no_mask() {
        for (config, turn) in [
            (None, None),
            (Some(Value::Null), None),
            (Some(json!({"b64_data":"AQID"})), Some(Value::Null)),
        ] {
            let body: Value = serde_json::from_slice(&mask_payload(config, turn).unwrap()).unwrap();
            assert!(body.get("mask").is_none());
        }
    }

    #[test]
    fn image_edit_mask_rejects_non_upload_shapes_without_echoing_content() {
        for mask in [
            json!("/private/mask.png"),
            json!("https://example.invalid/mask.png"),
            json!("data:image/png;base64,iVBORw0KGgo="),
            json!({}),
            json!({"b64_data":""}),
            json!({"b64_data":42}),
            json!([{"b64_data":"AQID"}]),
        ] {
            for (config, turn) in [(Some(mask.clone()), None), (None, Some(mask))] {
                let error = mask_payload(config, turn).unwrap_err().to_string();
                assert!(error.contains("mask must be a file descriptor"), "{error}");
                assert!(!error.contains("/private/") && !error.contains("example.invalid"));
            }
        }
    }

    fn payload_with_extras(
        config_extra: Option<Map<String, Value>>,
        turn_extra_body: Option<Map<String, Value>>,
    ) -> EndpointResult<Vec<u8>> {
        let endpoint = crate::endpoints::EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &crate::registry::EndpointId::new("image_edit").unwrap(),
                RawEndpointConfig {
                    extra: config_extra,
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let turns = [Turn {
            texts: vec![Media::new(vec!["edit this image".into()])],
            images: vec![Media::new(vec![
                "data:image/png;base64,iVBORw0KGgo=".into(),
            ])],
            extra_body: turn_extra_body,
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "model",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        Ok(endpoint
            .format_payload(&request)?
            .materialize_standalone()
            .unwrap()
            .to_vec())
    }

    /// `prompt`/`image`/`url` are endpoint-managed, so an authored value in
    /// either extra source is dropped. The oracle
    /// (`openai_image_edit.py::_merge_with_reserved_filter`) logs one warning
    /// per dropped key, labeled by its source and ordered endpoint extras
    /// first; the native formatter must disclose the same drops.
    #[test]
    fn image_edit_discloses_every_reserved_extra_key_it_ignores() {
        let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            payload_with_extras(
                Some(Map::from_iter([
                    ("prompt".into(), json!("config override")),
                    ("image".into(), json!("config override")),
                    ("url".into(), json!("https://example.invalid/x.png")),
                    ("seed".into(), json!(7)),
                ])),
                Some(Map::from_iter([
                    ("prompt".into(), json!("turn override")),
                    ("url".into(), json!("https://example.invalid/y.png")),
                ])),
            )
        });
        let body: Value = serde_json::from_slice(&result.unwrap()).unwrap();
        assert_eq!(body["prompt"], "edit this image");
        assert_eq!(body["image"]["b64_data"], "iVBORw0KGgo=");
        assert_eq!(body["seed"], 7);
        assert!(body.get("url").is_none());
        // Exactly once per dropped key: the oracle warns once per key, so a
        // duplicate would be a regression the presence check alone misses.
        for expected in [
            "--extra-inputs 'prompt' is managed by the endpoint and was ignored.",
            "--extra-inputs 'image' is managed by the endpoint and was ignored.",
            "--extra-inputs 'url' is managed by the endpoint and was ignored.",
            "extra_body 'prompt' is managed by the endpoint and was ignored.",
            "extra_body 'url' is managed by the endpoint and was ignored.",
        ] {
            assert_eq!(logs.matches(expected).count(), 1, "{expected:?} in: {logs}");
        }
        // The oracle merges endpoint extras before the turn body, so its
        // diagnostics keep that order; within one source it keeps the authored
        // key order, which this crate's `serde_json` `preserve_order` feature
        // carries through `Map` iteration.
        let positions: Vec<usize> = [
            "--extra-inputs 'prompt'",
            "--extra-inputs 'image'",
            "--extra-inputs 'url'",
            "extra_body 'prompt'",
            "extra_body 'url'",
        ]
        .iter()
        .map(|marker| {
            logs.find(marker)
                .unwrap_or_else(|| panic!("{marker} in: {logs}"))
        })
        .collect();
        assert!(
            positions.windows(2).all(|pair| pair[0] < pair[1]),
            "warnings out of order: {positions:?} in: {logs}"
        );
    }

    /// A well-formed request stays silent: unreserved extras are honored and
    /// the effective mask is consumed rather than ignored.
    #[test]
    fn image_edit_stays_quiet_for_honored_extras_and_a_consumed_mask() {
        let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            payload_with_extras(
                Some(Map::from_iter([
                    ("mask".into(), json!({"b64_data":"AQID"})),
                    ("seed".into(), json!(7)),
                ])),
                None,
            )
        });
        let body: Value = serde_json::from_slice(&result.unwrap()).unwrap();
        assert_eq!(body["mask"]["b64_data"], "AQID");
        assert_eq!(body["seed"], 7);
        assert!(!logs.contains("WARN"), "{logs}");
    }

    /// `mask` is a native enhancement, not a drop: only a value overridden by
    /// the other source is ignored, and that one is disclosed.
    #[test]
    fn image_edit_discloses_a_config_mask_superseded_by_the_turn() {
        let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            payload_with_extras(
                Some(Map::from_iter([(
                    "mask".into(),
                    json!({"b64_data":"AQID"}),
                )])),
                Some(Map::from_iter([(
                    "mask".into(),
                    json!({"b64_data":"BAUG"}),
                )])),
            )
        });
        let body: Value = serde_json::from_slice(&result.unwrap()).unwrap();
        assert_eq!(body["mask"]["b64_data"], "BAUG");
        assert!(
            logs.contains("--extra-inputs 'mask' is managed by the endpoint and was ignored."),
            "{logs}"
        );
        assert!(!logs.contains("extra_body 'mask'"), "{logs}");
    }

    /// A turn `mask: null` still overrides the config mask, so the config mask
    /// is reported as ignored while the turn's own null is never disclosed
    /// against itself. Without this, a `.filter(non-null)` simplification of
    /// the source match would silently stop reporting the ignored config mask.
    #[test]
    fn image_edit_discloses_a_config_mask_superseded_by_a_null_turn_mask() {
        let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            payload_with_extras(
                Some(Map::from_iter([(
                    "mask".into(),
                    json!({"b64_data":"AQID"}),
                )])),
                Some(Map::from_iter([("mask".into(), Value::Null)])),
            )
        });
        let body: Value = serde_json::from_slice(&result.unwrap()).unwrap();
        assert!(body.get("mask").is_none());
        assert!(
            logs.contains("--extra-inputs 'mask' is managed by the endpoint and was ignored."),
            "{logs}"
        );
        assert!(!logs.contains("extra_body 'mask'"), "{logs}");
    }

    #[test]
    fn image_edit_unrecognized_reference_remains_unknown() {
        for body in [
            Value::Null,
            json!({}),
            json!({"prompt":"edit this image"}),
            json!({"image":{"b64_data":""}}),
            json!({"url":""}),
        ] {
            let extracted = ImageEditEndpoint.extract_payload_inputs(&body);
            assert!(!extracted.owns_image_count, "{body}");
        }
    }
}
