// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::endpoints::contract::prepared_effective_model;

/// OpenAI-compatible audio transcription endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct AudioTranscriptionEndpoint;

static AUDIO_TRANSCRIPTION_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "audio_transcription",
        aliases: &[],
        description: "OpenAI audio transcription API",
        endpoint_path: Some("/v1/audio/transcriptions"),
        streaming_path: None,
        supports_streaming: false,
        produces_tokens: false,
        tokenizes_input: false,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: true,
        requires_polling: false,
        requires_inline_media: true,
        // Synthetic turns always carry the text prompt leg alongside generated
        // audio; the payload consumes the audio leg. Declared modalities describe
        // the accepted synthetic input surface, not the wire form.
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Audio,
        ],
        output_modalities: &[crate::endpoints::Modality::Text],
        metrics_title: "Audio Transcription Metrics",
        service_kind: "audio_transcription",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl Endpoint for AudioTranscriptionEndpoint {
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
        // A JSON body carries the transcript in `text` (response_format
        // json/verbose_json); a non-JSON body is the transcript itself
        // (response_format text/srt/vtt). A body that states no transcript — a
        // JSON object whose `text` is absent, null, or an empty string, or an
        // empty non-JSON body — yields no parsed response, as the pinned
        // oracle does (`if not text: return None`): its record layer then
        // classifies the contentless 2xx as a failed record. Returning an
        // error here instead would only move that same failure to an earlier
        // stage. A truthy non-string `text` is an uncertified edge:
        // the oracle hands it to its response-data constructor, while native
        // yields no parsed response.
        //
        // A JSON `null` body is not a JSON object: the oracle's `get_json`
        // reports it as absent and falls back to the raw text, so it must take
        // the same branch here.
        let text = match response.json.as_ref().filter(|value| !value.is_null()) {
            Some(value) => value.get("text").and_then(Value::as_str),
            None => response.raw.as_deref(),
        }
        // The oracle's falsy-text drop applies to both branches: an explicitly
        // empty `text` string and an empty raw body are both no-content.
        .filter(|text| !text.is_empty());
        let Some(text) = text else {
            return Ok(None);
        };
        let usage = response.json.as_ref().and_then(|v| v.get("usage")).cloned();
        Ok(Some(ParsedResponse {
            perf_ns: response.perf_ns,
            data: Some(ResponseData::Text {
                text: text.to_owned(),
            }),
            usage,
            sources: None,
            ..Default::default()
        }))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &AUDIO_TRANSCRIPTION_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for AudioTranscriptionEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &AUDIO_TRANSCRIPTION_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "AudioTranscriptionEndpoint",
    },
    descriptor: &AUDIO_TRANSCRIPTION_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::AudioTranscription),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            AudioTranscriptionEndpoint,
            crate::endpoints::EndpointType::AudioTranscription
        )
    ),
});

impl AudioTranscriptionEndpoint {
    /// Shared construction for ordinary dispatch formatting and the cold
    /// current-input compilation: the final body after every extras merge. The
    /// graph consumer requires a proven current-authored held WAV; earlier
    /// clips and unavailable provenance cannot supply its turn.
    fn current_audio_payload(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> EndpointResult<Map<String, Value>> {
        let turn = request.turns().last().ok_or_else(|| {
            EndpointError::InvalidRequest(
                "audio transcription requires an audio turn; scheduled synthetic runs can \
                 generate audio inputs with --audio-length-mean and --audio-batch-size; \
                 dag_jsonl graph runs require current-authored held WAV input_audio"
                    .into(),
            )
        })?;
        let audio = turn
            .audios
            .first()
            .and_then(|media| media.contents.first())
            .ok_or_else(|| {
                EndpointError::InvalidRequest(
                    "audio transcription requires audio content; scheduled synthetic runs can \
                     generate audio inputs with --audio-length-mean and --audio-batch-size; \
                     dag_jsonl graph runs require current-authored held WAV input_audio"
                        .into(),
                )
            })?;
        let file = build_audio_file_field(audio)?;
        let mut payload = Map::new();
        payload.insert("file".into(), file);
        payload.insert(
            "model".into(),
            Value::String(prepared_effective_model(request, turn)),
        );
        merge_audio_transcription_extra(&mut payload, config.extra.as_ref(), "--extra-inputs");
        merge_audio_transcription_extra(&mut payload, turn.extra_body.as_ref(), "extra_body");
        Ok(payload)
    }
}

impl PreparedEndpointBehavior for AudioTranscriptionEndpoint {
    fn graph_input_consumption(&self) -> Option<crate::endpoints::registry::GraphInputConsumption> {
        Some(crate::endpoints::registry::GraphInputConsumption::FirstAudio)
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        // Keep generation guidance scoped to scheduled synthetic input.
        let payload = self.current_audio_payload(request, config)?;
        Ok(BodyPlan::from_object(&payload)?)
    }

    fn compile_current_input_body(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> EndpointResult<Option<crate::endpoints::registry::PreparedCurrentInputBody>> {
        let payload = self.current_audio_payload(request, config)?;
        // Evidence is extracted from the final merged body itself — the exact
        // retained `file` wire, never a source-side re-selection — and only on
        // this cold path, so ordinary formatting never copies the clip. Codec
        // measurement belongs to the runtime's cold receipt.
        let audio = payload
            .get("file")
            .and_then(|file| file.get("b64_data"))
            .and_then(Value::as_str)
            .map_or(
                crate::endpoints::registry::RetainedInputAudio::Unknown,
                |wire| crate::endpoints::registry::RetainedInputAudio::Single(wire.to_string()),
            );
        Ok(Some(crate::endpoints::registry::PreparedCurrentInputBody {
            body: BodyPlan::from_object(&payload)?,
            audio,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::endpoints::models::{Media, Turn};
    use crate::endpoints::registry::RetainedInputAudio;
    use crate::model::exchange::credit::CreditPhase;
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;

    fn request_for<'a>(turns: &'a [Turn]) -> PreparedRequest<'a> {
        PreparedRequest::new(
            "primary-model",
            turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        )
    }

    fn materialized(body: &BodyPlan) -> Value {
        serde_json::from_slice(&body.materialize_standalone().unwrap()).unwrap()
    }

    /// A response with the JSON projection of `wire` when it parses, and the
    /// raw bytes always — the same shape the transport hands the parser.
    fn response(wire: &str) -> ServerResponse {
        ServerResponse {
            perf_ns: 100,
            json: serde_json::from_str(wire).ok(),
            raw: Some(wire.to_owned()),
        }
    }

    fn parsed_text(parsed: Option<ParsedResponse>) -> Option<String> {
        match parsed?.data {
            Some(ResponseData::Text { text }) => Some(text),
            other => panic!("audio transcription produced non-text data: {other:?}"),
        }
    }

    #[test]
    fn parse_response_reads_json_text_and_usage() {
        let parsed = AudioTranscriptionEndpoint
            .parse_response(&response(
                r#"{"text":"hello","usage":{"prompt_tokens":1,"total_tokens":2}}"#,
            ))
            .unwrap()
            .expect("a JSON body with text parses");
        assert_eq!(parsed.perf_ns, 100);
        assert_eq!(
            parsed.usage,
            Some(serde_json::json!({"prompt_tokens": 1, "total_tokens": 2}))
        );
        assert_eq!(parsed_text(Some(parsed)).as_deref(), Some("hello"));
    }

    /// The oracle returns no parsed response for a body with no transcript
    /// (an empty JSON object, a JSON object whose `text` is absent or null, or
    /// an empty non-JSON body) and its record layer then fails the contentless
    /// 2xx. Native reaches the same terminal outcome by returning `None` here
    /// rather than refusing at the parse stage. The explicitly
    /// empty `text` case has its own test below.
    #[test]
    fn parse_response_returns_no_parse_when_the_body_carries_no_transcript() {
        for wire in [r#"{}"#, r#"{"other":1}"#, r#"{"text":null}"#, ""] {
            let parsed = AudioTranscriptionEndpoint
                .parse_response(&response(wire))
                .unwrap_or_else(|error| panic!("{wire:?} must not error: {error}"));
            assert!(parsed.is_none(), "{wire:?} must produce no parsed response");
        }
    }

    #[test]
    fn parse_response_falls_back_to_the_raw_body() {
        let parsed = AudioTranscriptionEndpoint
            .parse_response(&response("raw transcript body"))
            .unwrap()
            .expect("a non-JSON body is the transcript");
        assert_eq!(
            parsed_text(Some(parsed)).as_deref(),
            Some("raw transcript body")
        );
    }

    /// A JSON `null` body is not a JSON object: the oracle's `get_json`
    /// reports it as absent and falls back to the raw text, so the literal
    /// `null` is the transcript.
    #[test]
    fn parse_response_treats_a_json_null_body_as_absent_json() {
        let parsed = AudioTranscriptionEndpoint
            .parse_response(&response("null"))
            .unwrap()
            .expect("a JSON null body falls back to the raw text");
        assert_eq!(parsed_text(Some(parsed)).as_deref(), Some("null"));
    }

    /// The oracle drops an explicitly empty transcript to no-content
    /// (`if not text: return None`), and its record layer then fails the
    /// contentless 2xx; native returns no parsed response for the same body
    /// and reaches the same record-level failure.
    #[test]
    fn parse_response_returns_no_parse_for_an_explicitly_empty_transcript() {
        let parsed = AudioTranscriptionEndpoint
            .parse_response(&response(r#"{"text":""}"#))
            .unwrap_or_else(|error| panic!("an empty transcript must not error: {error}"));
        assert!(
            parsed.is_none(),
            "an explicitly empty transcript produces no parsed response"
        );
    }

    #[test]
    fn current_input_body_returns_final_body_with_first_clip_evidence() {
        let first = STANDARD.encode(b"RIFF....first");
        let config = RawEndpointConfig {
            extra: Some(Map::from_iter([
                ("language".into(), Value::from("en")),
                ("file".into(), Value::from("reserved-cannot-override")),
            ])),
            ..RawEndpointConfig::default()
        };
        let turn = Turn {
            audios: vec![
                // The second content of the selected audio is never read.
                Media::new(vec![format!("wav,{first}"), "not,valid-base64!!!".into()]),
                // A second audio is never selected either.
                Media::new(vec!["also,ignored".into()]),
            ],
            extra_body: Some(Map::from_iter([("temperature".into(), Value::from(0.0))])),
            ..Turn::default()
        };
        let turns = [turn];
        let request = request_for(&turns);
        let endpoint = AudioTranscriptionEndpoint;
        let compiled = endpoint
            .compile_current_input_body(&request, &config)
            .unwrap()
            .expect("audio_transcription opts into current-input compilation");
        assert_eq!(compiled.audio, RetainedInputAudio::Single(first.clone()));
        let body = materialized(&compiled.body);
        assert_eq!(body["file"]["b64_data"], Value::from(first));
        assert_eq!(body["file"]["filename"], Value::from("audio.wav"));
        assert_eq!(body["file"]["content_type"], Value::from("audio/wav"));
        assert_eq!(body["model"], Value::from("primary-model"));
        assert_eq!(body["language"], Value::from("en"));
        assert_eq!(body["temperature"], Value::from(0.0));
        // The same construction serves ordinary dispatch formatting.
        let ordinary = endpoint.format_prepared_payload(&request, &config).unwrap();
        assert_eq!(
            materialized(&ordinary),
            body,
            "receipt body and ordinary dispatch body are the same final body"
        );
    }

    #[test]
    fn current_input_body_without_audio_keeps_the_ordinary_refusal() {
        let turns = [Turn::default()];
        let request = request_for(&turns);
        let config = RawEndpointConfig::default();
        for result in [
            AudioTranscriptionEndpoint
                .compile_current_input_body(&request, &config)
                .map(|_| ()),
            AudioTranscriptionEndpoint
                .format_prepared_payload(&request, &config)
                .map(|_| ()),
        ] {
            let error = result.unwrap_err().to_string();
            assert!(
                error.contains("requires an audio turn")
                    || error.contains("requires audio content"),
                "{error}"
            );
        }
    }
}
