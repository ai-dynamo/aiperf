// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hosted prompt ids use live client input accounting, with exact live-count
//! parity for prompts without reply splices.
//!
//! A hosted request sends no body, so its prompt ids are its whole input. They
//! are rendered from the body the live endpoint would send for the same turn:
//! the run's prepared endpoint formats it (its dialect decides what reaches the
//! wire: Chat drops `raw_system`, Completions drops tools, Messages carries
//! `raw_system` as its `system` array), the endpoint's own extractor reads it,
//! and live accounting's one rendering tokenizes it
//! (`EndpointInputTokenCounter::encode_extracted`). The ids' length is the
//! client input count the live run records for that body.
//!
//! A graph prompt that carries a recorded reply renders its static content
//! once, with each reply message's content replaced by a private-use
//! sentinel. The extracted text is split at the sentinels and each reply's
//! engine ids are spliced where its sentinel landed, so everything the body
//! carries once (profile defaults, tools, system text, a template's literal
//! text) renders once, and a reply reaches the ids exactly where, and as
//! often as, the endpoint placed its text. A body that never reads a reply
//! (a template that ignores the history, an override that replaces the
//! prompt) carries no sentinel and so no reply, as its live body holds none.
//! Static segments around those sentinels are encoded independently. The host
//! does not retain the server's actual reply text, so cross-reply BPE merges
//! and live input-token-count parity for reply-spliced prompts are explicitly
//! outside the contract; complete engine reply sequences and one-time static
//! rendering are the guarantees.

use std::sync::Arc;

use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpoint, PreparedRequest, models::Turn};
use aiperf_core::model::exchange::{TextTokenizer, credit::CreditPhase};
use aiperf_core::request_execution::token_accounting::{EndpointInputTokenCounter, ReplySplice};

use crate::hosted::EmbedError;

/// The run's default endpoint and input accounting, shared by every prompt a
/// preparation renders.
pub struct HostedRenderer {
    endpoint: Box<dyn PreparedEndpoint>,
    counter: EndpointInputTokenCounter,
    model: String,
}

/// Cloneable construction inputs for the default profile's mode-specific
/// renderers. Building is deferred until a node actually selects that mode, so
/// an endpoint that supports only one mode never constructs the other.
#[derive(Clone)]
pub struct HostedRendererFactory {
    endpoints: EndpointRegistry,
    profile: aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2,
    model: String,
    tokenizer: Arc<dyn TextTokenizer>,
    apply_chat_template: bool,
}

impl HostedRendererFactory {
    /// Retain the validated default profile and shared tokenizer/registry
    /// inputs without constructing either streaming mode.
    pub fn new(
        endpoints: EndpointRegistry,
        profile: aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2,
        model: String,
        tokenizer: Arc<dyn TextTokenizer>,
        apply_chat_template: bool,
    ) -> Self {
        Self {
            endpoints,
            profile,
            model,
            tokenizer,
            apply_chat_template,
        }
    }

    /// Build the authored mode with `None`, or a live graph-selected mode with
    /// `Some(streaming)`, through the same registry and validated profile.
    pub fn build(&self, streaming: Option<bool>) -> Result<HostedRenderer, EmbedError> {
        let mut profile = self.profile.clone();
        if let Some(streaming) = streaming {
            profile.config.streaming = streaming;
        }
        HostedRenderer::new(
            &self.endpoints,
            &profile,
            self.model.clone(),
            self.tokenizer.clone(),
            self.apply_chat_template,
        )
    }
}

/// The complete request identity an endpoint body is formatted under.
#[derive(Clone, Copy, Default)]
pub(crate) struct RequestContext<'a> {
    /// The host system prompt.
    pub(crate) system: Option<&'a Arc<str>>,
    /// The request's transport identifier, when the producer assigns one.
    pub(crate) x_request_id: Option<&'a str>,
    /// The request's correlation identity.
    pub(crate) x_correlation_id: Option<&'a str>,
    /// The authored conversation identity.
    pub(crate) conversation_id: Option<&'a str>,
}

impl<'a> RequestContext<'a> {
    /// The live graph worker uses one wire identity for correlation and
    /// conversation, with no separately assigned request identifier.
    pub(crate) fn graph(system: Option<&'a Arc<str>>, session: Option<&'a str>) -> Self {
        Self {
            system,
            x_correlation_id: session,
            conversation_id: session,
            ..Self::default()
        }
    }

    /// Native scheduled materialization supplies the authored conversation id
    /// and no graph-style correlation identity.
    pub(crate) fn scheduled(conversation_id: &'a str) -> Self {
        Self {
            conversation_id: Some(conversation_id),
            ..Self::default()
        }
    }
}

/// A formatted body carries image, audio or video input. Hosted prompts are
/// token-only and no processor supplies their encoder geometry, so accepting
/// the text alone would understate the workload.
#[derive(Debug)]
pub(crate) struct BodyMedia {
    image: bool,
    audio: bool,
    video: bool,
}

impl BodyMedia {
    /// The media kinds the body carries, in a stable order.
    fn kinds(&self) -> Vec<&'static str> {
        [
            (self.image, "image"),
            (self.audio, "audio"),
            (self.video, "video"),
        ]
        .into_iter()
        .filter_map(|(present, kind)| present.then_some(kind))
        .collect()
    }
}

impl std::fmt::Display for BodyMedia {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "the formatted request body carries {} input",
            self.kinds().join(" and ")
        )
    }
}

impl std::error::Error for BodyMedia {}

/// The refusal for a render error. Image-only media keeps the typed image
/// geometry refusal; audio or video names its own kind, because no image
/// loader supplies its token geometry.
pub(crate) fn refusal(error: &anyhow::Error) -> Option<EmbedError> {
    let media = error.downcast_ref::<BodyMedia>()?;
    if !media.audio && !media.video {
        return Some(crate::hosted::media::missing_image_geometry());
    }
    let kinds = media.kinds().join(" and ");
    Some(EmbedError::Unsupported {
        what: format!("hosted {kinds} input"),
        why: format!(
            "hosted prompts are token-only and no processor supplies {kinds} encoder token geometry, so rendering the body's text alone would understate the workload"
        ),
    })
}

impl HostedRenderer {
    /// Prepare the run's resolved default endpoint profile exactly as a live
    /// worker prepares it, from the run's own registry, with the run tokenizer
    /// and template policy live accounting uses.
    pub(crate) fn new(
        endpoints: &EndpointRegistry,
        profile: &aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2,
        model: String,
        tokenizer: Arc<dyn TextTokenizer>,
        apply_chat_template: bool,
    ) -> Result<Self, EmbedError> {
        let endpoint = endpoints
            .prepare(&profile.endpoint_id, profile.config.clone())
            .map_err(lowering)?;
        Ok(Self {
            endpoint,
            counter: EndpointInputTokenCounter::new(tokenizer, apply_chat_template),
            model,
        })
    }

    fn extract(
        &self,
        turn: &Turn,
        request: RequestContext<'_>,
        phase: CreditPhase,
    ) -> anyhow::Result<aiperf_core::endpoints::models::ExtractedPayload> {
        let model = turn.model.as_deref().unwrap_or(&self.model);
        let prepared = PreparedRequest::new(
            model,
            std::slice::from_ref(turn),
            request.system.cloned(),
            None,
            phase,
            request.x_request_id,
            request.x_correlation_id,
            request.conversation_id,
        );
        let body = self
            .endpoint
            .format_payload(&prepared)?
            .materialize_standalone()?;
        self.extract_materialized(&body)
    }

    /// Extract the actual materialized request body with the same endpoint
    /// consumer live accounting uses.
    fn extract_materialized(
        &self,
        body: &[u8],
    ) -> anyhow::Result<aiperf_core::endpoints::models::ExtractedPayload> {
        let body: serde_json::Value = serde_json::from_slice(body)?;
        let extracted = self.endpoint.extract_payload_inputs(&body);
        let media = BodyMedia {
            image: extracted.image_count > 0,
            audio: extracted.audio_count > 0,
            video: extracted.video_count > 0,
        };
        if media.image || media.audio || media.video {
            return Err(media.into());
        }
        Ok(extracted)
    }

    /// The ids live accounting counts for the body the endpoint formats from
    /// `turn` under its full request context. `None` when that body holds
    /// nothing tokenizable; a [`BodyMedia`] error when it carries media.
    pub(crate) fn render(
        &self,
        turn: &Turn,
        request: RequestContext<'_>,
        phase: CreditPhase,
    ) -> anyhow::Result<Option<Vec<u32>>> {
        let extracted = self.extract(turn, request, phase)?;
        self.counter
            .encode_extracted(&extracted)
            .map_err(anyhow::Error::msg)
    }

    /// Tokenize the exact request body materialized for emission, retaining
    /// phase, conversation identity, streaming and every endpoint override
    /// already resolved into its bytes.
    pub(crate) fn render_materialized(&self, body: &[u8]) -> anyhow::Result<Option<Vec<u32>>> {
        let extracted = self.extract_materialized(body)?;
        self.counter
            .encode_extracted(&extracted)
            .map_err(anyhow::Error::msg)
    }

    /// [`Self::render`] for a graph body under its live request identity,
    /// with the live graph worker's logical-text projection, and with each
    /// recorded reply's engine ids where the rendering carries the reply.
    ///
    /// `turn.raw_messages` holds a placeholder at each `replies` position.
    /// The body is formatted with each reply message's probe and control, then
    /// once per omitted reply with its ordinary witness while all other replies
    /// remain probes. Live accounting's own rendering
    /// (`EndpointInputTokenCounter::encode_extracted_spliced`) proves each
    /// reply is carried only verbatim and splices its ids there. The probe,
    /// control and witness strings are minted under the first salt whose
    /// strings occur nowhere in the authored turn, host system prompt,
    /// request identity or endpoint configuration, so authored text can never
    /// be read as a reply.
    #[cfg(test)]
    pub(crate) fn render_graph(
        &self,
        turn: &Turn,
        request: RequestContext<'_>,
        replies: &[(usize, &[u32])],
        phase: CreditPhase,
    ) -> anyhow::Result<Option<Vec<u32>>> {
        self.render_graph_with_authored_prefix(turn, request, replies, phase)
            .map(|ids| ids.map(|(ids, _)| ids))
    }

    /// [`Self::render_graph`], also returning the ids before the first reply
    /// carried by the rendering. This is the hosted graph's authored KV prefix.
    pub(crate) fn render_graph_with_authored_prefix(
        &self,
        turn: &Turn,
        request: RequestContext<'_>,
        replies: &[(usize, &[u32])],
        phase: CreditPhase,
    ) -> anyhow::Result<Option<(Vec<u32>, usize)>> {
        if replies.is_empty() {
            let mut turn = turn.clone();
            self.project_graph_text(&mut turn);
            let extracted = self.extract(&turn, request, phase)?;
            return self
                .counter
                .encode_extracted(&extracted)
                .map(|ids| {
                    ids.map(|ids| {
                        let authored_prefix = ids.len();
                        (ids, authored_prefix)
                    })
                })
                .map_err(anyhow::Error::msg);
        }
        let authored = [
            serde_json::to_string(turn)?,
            request.system.map_or("", AsRef::as_ref).to_owned(),
            request.x_request_id.unwrap_or_default().to_owned(),
            request.x_correlation_id.unwrap_or_default().to_owned(),
            request.conversation_id.unwrap_or_default().to_owned(),
            serde_json::to_string(self.endpoint.config().as_raw())?,
        ]
        .join("\n");
        let splices = (0_u64..)
            .map(|salt| {
                replies
                    .iter()
                    .enumerate()
                    .map(|(index, (_, ids))| ReplySplice::new(salt, index, ids))
                    .collect::<Vec<_>>()
            })
            .find(|splices| !splices.iter().any(|splice| splice.occurs_in(&authored)))
            .ok_or_else(|| anyhow::anyhow!("no reply splice salt is absent from the prompt"))?;
        #[derive(Clone, Copy)]
        enum Variant {
            Probe,
            Control,
            Witness(usize),
        }
        let variant = |variant: Variant| -> anyhow::Result<_> {
            let mut turn = turn.clone();
            let messages = turn
                .raw_messages
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("a reply-spliced graph turn has no messages"))?;
            for (reply_index, ((position, _), splice)) in replies.iter().zip(&splices).enumerate() {
                let content = match variant {
                    Variant::Probe => &splice.probe,
                    Variant::Control => &splice.control,
                    Variant::Witness(witness) if witness == reply_index => &splice.witness,
                    Variant::Witness(_) => &splice.probe,
                };
                *messages
                    .get_mut(*position)
                    .ok_or_else(|| anyhow::anyhow!("reply position is outside the messages"))? =
                    serde_json::json!({"role": "assistant", "content": content});
            }
            self.project_graph_text(&mut turn);
            self.extract(&turn, request, phase)
        };
        let probe = variant(Variant::Probe)?;
        let control = variant(Variant::Control)?;
        let carried = self
            .counter
            .reply_probes_present(&probe, &splices)
            .map_err(anyhow::Error::msg)?;
        let witnesses = carried
            .iter()
            .enumerate()
            .map(|(index, carried)| {
                if *carried {
                    // The counter never reads a carried reply's witness. Avoid
                    // its whole-history render and retain only the slot.
                    Ok(probe.clone())
                } else {
                    variant(Variant::Witness(index))
                }
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        self.counter
            .encode_extracted_spliced_with_authored_prefix(&probe, &control, &witnesses, &splices)
            .map_err(anyhow::Error::msg)
    }

    /// The live graph worker's logical-text projection (`formatter_turn`):
    /// an endpoint that reads only `Turn.texts` (Completions) receives the
    /// authored messages' logical text, exactly as the live graph body does.
    pub(crate) fn project_graph_text(&self, turn: &mut Turn) {
        if self.endpoint.needs_graph_logical_text()
            && turn.texts.is_empty()
            && let Some(messages) = &turn.raw_messages
        {
            turn.texts
                .extend(crate::graph::materialize::logical_text::from_messages(
                    messages,
                ));
        }
    }
}

fn lowering(error: impl std::fmt::Display) -> EmbedError {
    EmbedError::Lowering(Box::new(std::io::Error::other(error.to_string())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn renderer(endpoint: &str) -> HostedRenderer {
        renderer_with(endpoint, None)
    }

    /// A renderer whose profile carries the body defaults `extra`.
    fn renderer_with(endpoint: &str, extra: Option<serde_json::Value>) -> HostedRenderer {
        let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
        let id = aiperf_core::registry::registry_id::RegistryId::new(endpoint).unwrap();
        let config = aiperf_core::endpoints::RawEndpointConfig {
            extra: extra.map(|extra| extra.as_object().unwrap().clone()),
            ..aiperf_core::endpoints::RawEndpointConfig::default()
        };
        let tokenizer: Arc<dyn TextTokenizer> =
            Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin());
        HostedRenderer {
            endpoint: registry.prepare(&id, config).unwrap(),
            counter: EndpointInputTokenCounter::new(tokenizer, false),
            model: "mock-model".into(),
        }
    }

    /// The endpoint's dialect decides what reaches the rendered ids: Chat
    /// sends tools, Completions does not, exactly as their live bodies do.
    #[test]
    fn the_endpoint_dialect_selects_the_rendered_fields() {
        let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
        let tools = vec![json!({"type": "function", "function": {"name": "read_file"}})];
        let turn = Turn {
            texts: vec![aiperf_core::endpoints::models::Media::new(vec![
                "hello".into(),
            ])],
            raw_tools: Some(tools),
            ..Turn::default()
        };
        let completions = renderer("completions")
            .render(&turn, RequestContext::default(), CreditPhase::Profiling)
            .unwrap();
        assert_eq!(completions, Some(tokenizer.encode("hello").unwrap()));
        let chat = renderer("chat")
            .render(&turn, RequestContext::default(), CreditPhase::Profiling)
            .unwrap();
        assert_eq!(chat, Some(tokenizer.encode("hello read_file").unwrap()));
    }

    /// Media in the formatted body is refused rather than rendered as text.
    #[test]
    fn media_in_the_formatted_body_is_refused() {
        let turn = Turn {
            raw_payload: Some(json!({"messages": [{"role": "user", "content": [
                {"type": "text", "text": "hello"},
                {"type": "image_url", "image_url": {"url": "https://example.invalid/i.png"}}
            ]}]})),
            ..Turn::default()
        };
        let error = renderer("raw")
            .render(&turn, RequestContext::default(), CreditPhase::Profiling)
            .unwrap_err();
        assert!(refusal(&error).is_some(), "{error}");
    }

    /// Audio and video name their own kind rather than the image loader's
    /// geometry refusal.
    #[test]
    fn audio_and_video_refusals_name_their_media_kind() {
        for (part, kind) in [
            (
                json!({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}),
                "audio",
            ),
            (
                json!({"type": "video_url", "video_url": {"url": "https://example.invalid/v.mp4"}}),
                "video",
            ),
        ] {
            let turn = Turn {
                raw_messages: Some(vec![json!({"role": "user", "content": [
                    {"type": "text", "text": "hello"}, part
                ]})]),
                ..Turn::default()
            };
            let error = renderer("chat")
                .render(&turn, RequestContext::default(), CreditPhase::Profiling)
                .unwrap_err();
            let Some(EmbedError::Unsupported { what, why }) = refusal(&error) else {
                panic!("{error}");
            };
            assert_eq!(what, format!("hosted {kind} input"));
            assert!(why.contains(kind) && !why.contains("pixel"), "{why}");
        }
    }

    /// A template renderer whose body template is `template`.
    fn template_renderer(template: &str) -> HostedRenderer {
        let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
        let id = aiperf_core::registry::registry_id::RegistryId::new("template").unwrap();
        let config = aiperf_core::endpoints::RawEndpointConfig {
            template: Some(template.into()),
            ..aiperf_core::endpoints::RawEndpointConfig::default()
        };
        let tokenizer: Arc<dyn TextTokenizer> =
            Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin());
        HostedRenderer {
            endpoint: registry.prepare(&id, config).unwrap(),
            counter: EndpointInputTokenCounter::new(tokenizer, false),
            model: "mock-model".into(),
        }
    }

    /// `hello`, a reply slot, then `content`.
    fn spliced_turn(content: &str) -> Turn {
        Turn {
            raw_messages: Some(vec![
                json!({"role": "user", "content": "hello"}),
                serde_json::Value::Null,
                json!({"role": "user", "content": content}),
            ]),
            ..Turn::default()
        }
    }

    /// A spliced body is formatted once: the profile's `extra.system` renders
    /// once, the reply's engine ids land where the reply is, and the joining
    /// spaces around it are preserved as live accounting produced them.
    #[test]
    fn a_spliced_body_renders_profile_defaults_once_around_the_reply() {
        let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
        let renderer = renderer_with(
            "messages",
            Some(json!({"system": [{"type": "text", "text": "vendor rules"}]})),
        );
        let reply_ids = [777_777];
        let ids = renderer
            .render_graph(
                &spliced_turn("next"),
                RequestContext::default(),
                &[(1, &reply_ids)],
                CreditPhase::Profiling,
            )
            .unwrap()
            .unwrap();
        let expected = [
            tokenizer.encode("vendor rules hello ").unwrap(),
            reply_ids.to_vec(),
            tokenizer.encode(" next").unwrap(),
        ]
        .concat();
        assert_eq!(ids, expected);
    }

    /// A selective template carries the assistant reply it reads and ignores
    /// another without treating that intentional omission as a transform.
    #[test]
    fn a_selective_template_carries_only_the_reply_it_reads() {
        let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
        let renderer = template_renderer(
            r#"{"prompt": "{{ turn.raw_messages[0].content }} {{ turn.raw_messages[1].content }} {{ turn.raw_messages[4].content }}"}"#,
        );
        let turn = Turn {
            raw_messages: Some(vec![
                json!({"role": "user", "content": "hello"}),
                serde_json::Value::Null,
                json!({"role": "user", "content": "middle"}),
                serde_json::Value::Null,
                json!({"role": "user", "content": "next"}),
            ]),
            ..Turn::default()
        };
        let first = [111_111, 111_112];
        let second = [222_222, 222_223];
        let ids = renderer
            .render_graph(
                &turn,
                RequestContext::default(),
                &[(1, &first), (3, &second)],
                CreditPhase::Profiling,
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            ids,
            [
                tokenizer.encode("hello ").unwrap(),
                first.to_vec(),
                tokenizer.encode(" next").unwrap(),
            ]
            .concat()
        );
    }

    /// A template that uses the reply text other than verbatim (either case
    /// change, including lowercase sentinels, or its length) is refused:
    /// neither keeps the reply's position.
    #[test]
    fn a_reply_dependent_transformation_is_refused() {
        for template in [
            r#"{"prompt": {{ (turn.raw_messages | map(attribute="content") | join(" ") | upper) | tojson }}}"#,
            r#"{"prompt": {{ (turn.raw_messages | map(attribute="content") | join(" ") | lower) | tojson }}}"#,
            r#"{"prompt": "{% for m in turn.raw_messages %}{{ m.content | length }} {% endfor %}"}"#,
        ] {
            let error = template_renderer(template)
                .render_graph(
                    &spliced_turn("next"),
                    RequestContext::default(),
                    &[(1, &[777_777])],
                    CreditPhase::Profiling,
                )
                .unwrap_err();
            assert!(error.to_string().contains("other than verbatim"), "{error}");
        }
    }

    /// Authored text that spells any reply marker is authored text: it is
    /// neither read as a reply nor refused.
    #[test]
    fn authored_marker_text_is_never_a_reply() {
        let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
        let reply_ids = [777_777];
        let collision = ReplySplice::new(0, 0, &reply_ids).probe;
        for authored in [
            format!("explain {collision} behavior"),
            "explain \u{E000}aiperf-reply-0\u{E001} behavior".to_owned(),
            "explain aiperf-reply- behavior".to_owned(),
        ] {
            let ids = renderer("chat")
                .render_graph(
                    &spliced_turn(&authored),
                    RequestContext::default(),
                    &[(1, &reply_ids)],
                    CreditPhase::Profiling,
                )
                .unwrap()
                .unwrap();
            let expected = [
                tokenizer.encode("hello ").unwrap(),
                reply_ids.to_vec(),
                tokenizer.encode(&format!(" {authored}")).unwrap(),
            ]
            .concat();
            assert_eq!(ids, expected, "{authored:?}");
        }
    }

    /// The exact materialized body, rather than a profiling-only preparation
    /// projection with no conversation identity, drives scheduled emission.
    #[test]
    fn materialized_bodies_retain_phase_and_conversation_identity() {
        let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
        let renderer = template_renderer(
            r#"{"prompt":"{{ request_info.conversation_id }}:{{ request_info.credit_phase }}"}"#,
        );
        let turn = Turn {
            texts: vec![aiperf_core::endpoints::models::Media::new(vec![
                "hello".into(),
            ])],
            ..Turn::default()
        };
        for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
            let request = PreparedRequest::new(
                "mock-model",
                std::slice::from_ref(&turn),
                None,
                None,
                phase,
                None,
                None,
                Some("authored-conversation"),
            );
            let body = renderer
                .endpoint
                .format_payload(&request)
                .unwrap()
                .materialize_standalone()
                .unwrap();
            let ids = renderer.render_materialized(&body).unwrap().unwrap();
            let phase = match phase {
                CreditPhase::Warmup => "warmup",
                CreditPhase::Profiling => "profiling",
            };
            assert_eq!(
                ids,
                tokenizer
                    .encode(&format!("authored-conversation:{phase}"))
                    .unwrap()
            );
        }
    }

    /// Completions reads only `Turn.texts`: the graph projection gives a
    /// message-only chunk its logical text, as the live graph worker does.
    #[test]
    fn completions_chunks_render_their_logical_text() {
        let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
        let completions = renderer("completions");
        let mut turn = Turn {
            raw_messages: Some(vec![json!({"role": "user", "content": "hello"})]),
            ..Turn::default()
        };
        completions.project_graph_text(&mut turn);
        let ids = completions
            .render(&turn, RequestContext::default(), CreditPhase::Profiling)
            .unwrap();
        assert_eq!(ids, Some(tokenizer.encode("hello").unwrap()));
    }
}
