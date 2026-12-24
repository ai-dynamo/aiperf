# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from abc import ABC, abstractmethod
from base64 import b64decode
from collections.abc import Callable
from functools import partial
from typing import Any, ClassVar

from aiperf.common.constants import SYSTEM_PROMPT_JOIN_SEP
from aiperf.common.enums import MediaType
from aiperf.common.environment import Environment
from aiperf.common.mixins import AIPerfLoggerMixin
from aiperf.common.models import (
    BaseResponseData,
    EmbeddingResponseData,
    ExtractedPayload,
    Image,
    InferenceServerResponse,
    Media,
    ModelEndpointInfo,
    ParsedResponse,
    RankingsResponseData,
    ReasoningResponseData,
    RequestInfo,
    RequestRecord,
    Text,
    TextResponseData,
    Turn,
)
from aiperf.common.types import RequestOutputT
from aiperf.endpoints.payload_extraction import embedding_response_format

# bfloat16 arrives as raw 16-bit words. NIM represents packed binary and
# ubinary output as signed and unsigned bytes, respectively.
_BASE64_EMBEDDING_KINDS = {
    "float": "f4",
    "float32": "f4",
    "float16": "f2",
    "bfloat16": "bf16",
    "int8": "i1",
    "uint8": "u1",
    "binary": "i1",
    "ubinary": "u1",
}
_BASE64_BYTE_ORDERS = {"native": "<", "little": "<", "big": ">"}


def _decode_base64_embedding(
    encoded: str, dtype: str, endianness: str
) -> list[float] | list[int]:
    kind = _BASE64_EMBEDDING_KINDS.get(dtype)
    byte_order = _BASE64_BYTE_ORDERS.get(endianness)
    if kind is None or byte_order is None:
        raise ValueError(
            f"Unsupported base64 embedding format: type {dtype!r}, "
            f"endianness {endianness!r}"
        )
    import numpy as np

    try:
        raw = b64decode(encoded, validate=True)
        if kind == "bf16":
            words = np.frombuffer(raw, dtype=f"{byte_order}u2").astype(np.uint32)
            return (words << 16).view(np.float32).tolist()
        return np.frombuffer(raw, dtype=f"{byte_order}{kind}").tolist()
    except ValueError as exc:
        raise ValueError(f"Invalid base64 {dtype} embedding") from exc


class BaseEndpoint(AIPerfLoggerMixin, ABC):
    """Base for all endpoints.

    Endpoints handle API-specific formatting and parsing.
    """

    def __init__(self, model_endpoint: ModelEndpointInfo, **kwargs):
        super().__init__(**kwargs)
        self.model_endpoint = model_endpoint

    def get_endpoint_headers(self, request_info: RequestInfo) -> dict[str, str]:
        """Get endpoint headers (auth + user custom). Override to customize."""
        cfg = self.model_endpoint.endpoint
        headers = dict(cfg.headers) if cfg.headers else {}
        if cfg.api_key and not cfg.auth_type:
            headers["Authorization"] = f"Bearer {cfg.api_key}"
        return headers

    def get_endpoint_params(self, request_info: RequestInfo) -> dict[str, str]:
        """Get endpoint URL query params (e.g., api-version). Override to customize."""
        cfg = self.model_endpoint.endpoint
        return dict(cfg.url_params) if cfg.url_params else {}

    @abstractmethod
    def format_payload(self, request_info: RequestInfo) -> RequestOutputT:
        """Format request payload from RequestInfo.

        Uses request_info.turns[0] as the turn data (currently hardcoded to first turn).
        """

    @staticmethod
    def _reject_raw_messages(request_info: RequestInfo) -> None:
        """Fail loudly on endpoints that cannot place ``raw_messages`` on the wire.

        Endpoints that build their payload from ``turn.texts`` / ``images`` /
        ``audios`` never read ``raw_messages``, so authored messages would be
        dropped without any error. A turn that also carries text or media is
        fine: loaders such as the accuracy loader fill both, so that each kind
        of endpoint can use the form it reads.
        """
        if not any(
            turn.raw_messages
            and not (turn.texts or turn.images or turn.audios or turn.videos)
            for turn in request_info.turns
        ):
            return
        endpoint_type = request_info.model_endpoint.endpoint.type
        raise ValueError(
            f"{endpoint_type} endpoint does not support raw_messages; author the "
            "prompt as text, or use a chat-style endpoint such as --endpoint-type chat"
        )

    @abstractmethod
    def parse_response(
        self, response: InferenceServerResponse
    ) -> ParsedResponse | None:
        """Parse response. Return None to skip."""

    def extract_response_data(self, record: RequestRecord) -> list[ParsedResponse]:
        """Extract parsed data from record.

        Args:
            record: Request record containing responses to parse

        Returns:
            List of successfully parsed responses
        """
        if record._parsed_responses_cache is not None:
            return record._parsed_responses_cache

        parse = self.parse_response
        if record.embedding_response_format is not None:
            parse = partial(
                self._parse_embedding_response,
                embedding_format=record.embedding_response_format,
            )
        parsed_responses = [
            parsed for response in record.responses if (parsed := parse(response))
        ]
        record._parsed_responses_cache = parsed_responses
        return parsed_responses

    def _parse_embedding_response(
        self,
        response: InferenceServerResponse,
        *,
        embedding_format: tuple[str, str] | None = None,
    ) -> ParsedResponse | None:
        return self.parse_response(response)

    def extract_response_id(self, record: RequestRecord) -> str | None:
        """Extract server-generated response ID for stateful session chaining.

        Default returns None (stateless). Subclasses implementing stateful protocols
        (e.g. ResponsesEndpoint) override this.
        """
        return None

    def is_truncated(self, record: RequestRecord) -> bool:
        """True when the server reports the response stopped because it hit the
        output-token cap (``max_tokens``).

        Endpoints without a stop-reason signal return False.
        """
        return False

    @staticmethod
    def _choices_finish_reason_is_length(record: RequestRecord) -> bool:
        """OpenAI ``choices[0].finish_reason == "length"`` check, shared by the
        Chat Completions and Completions endpoints.

        Walks responses in reverse so a stream is decided by its last
        finish-bearing chunk (the trailing usage-only chunk has empty
        ``choices`` and is skipped) without scanning every token chunk.
        """
        for response in reversed(record.responses):
            json_obj = response.get_json()
            if not isinstance(json_obj, dict):
                continue
            choices = json_obj.get("choices")
            if (
                not isinstance(choices, list)
                or not choices
                or not isinstance(choices[0], dict)
            ):
                continue
            finish_reason = choices[0].get("finish_reason")
            if finish_reason is not None:
                return finish_reason == "length"
        return False

    def process_responses(
        self,
        record: RequestRecord,
        *,
        capture_assistant_turn: bool,
    ) -> tuple[list[ParsedResponse], Turn | None]:
        """Parse a completed response stream and optionally capture its replay turn.

        The parsed responses are cached on the worker-local record so endpoint
        replay logic and request timing calculations share the same objects.
        Endpoint implementations that need raw structured response fields can
        override this method to collect both representations in one pass.
        """
        parsed_responses = self.extract_response_data(record)
        assistant_turn = (
            self.build_assistant_turn(record) if capture_assistant_turn else None
        )
        return parsed_responses, assistant_turn

    @staticmethod
    def extract_spec_decode_stats(json_obj: dict[str, Any]) -> dict[str, Any] | None:
        """Capture the raw speculative-decoding payload, wherever the engine put it.

        Four placements are recognized:

        - **Response root** ``metrics.speculative_decoding`` (vLLM), on the body
          non-streaming or on the trailing usage chunk (empty ``choices``)
          streaming, when the server runs with
          ``--per-request-spec-decode-metrics``.
        - **Per choice** ``choices[0].speculative_decoding`` (TensorRT-LLM), on
          the body non-streaming or on the terminal chunk's choice (the one
          carrying ``finish_reason``) streaming, when the server sets
          ``per_request_spec_decode_stats``.
        - **Response extension** ``sglext.spec_tokens_details`` (SGLang),
          on the body or a separate streaming chunk with empty ``choices``,
          when the request sets ``return_spec_tokens_details: true``.
          Multi-sequence responses use a list, which is excluded.
        - **Response root** ``timings`` (llama.cpp), on the body non-streaming
          or on the last chunk streaming, or on every chunk when the request
          sets ``timings_per_token``. Present whether or not the request
          drafted.

        ``metrics.speculative_decoding`` wins when multiple placements appear,
        and ``timings`` has the lowest precedence. Captured verbatim and
        uninterpreted so a ``SpecDecodeAdapterProtocol`` owns the engine-specific
        interpretation downstream; None when absent.

        A response with more than one choice is an ``n > 1`` or multi-prompt
        non-streaming request; its per-choice, SGLang, and ``timings`` payloads
        are suppressed (SGLang reports only the first prompt's details as an
        object when ``n == 1``, and llama.cpp keeps only the first sequence's
        ``timings``) because a single per-request record cannot attribute
        request-level usage to one sequence -- reporting one choice's acceptance
        alongside all choices' token count would be a mixed, misleading record.
        (``n > 1`` streaming is suppressed in the parser from the request's own
        ``n``, since each sequence's stats arrive on separate chunks and a
        sequence that never drafted sends none.)
        ``metrics.speculative_decoding`` needs no such guard: vLLM populates it
        only for single-sequence requests, leaving it ``null`` otherwise.
        """
        metrics = json_obj.get("metrics")
        if isinstance(metrics, dict):
            stats = metrics.get("speculative_decoding")
            if isinstance(stats, dict):
                return stats

        choices = json_obj.get("choices")
        if isinstance(choices, list) and len(choices) > 1:
            return None

        sglext = json_obj.get("sglext")
        if isinstance(sglext, dict):
            stats = sglext.get("spec_tokens_details")
            if isinstance(stats, dict):
                return stats

        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            stats = choices[0].get("speculative_decoding")
            if isinstance(stats, dict):
                return stats

        timings = json_obj.get("timings")
        return timings if isinstance(timings, dict) else None

    def build_assistant_turn(self, record: RequestRecord) -> Turn | None:
        """Build a Turn representing the assistant response for context replay.

        Used by the worker after each request to capture the model's reply
        so subsequent turns in the same session - and FORK-mode DAG children
        that inherit the parent's history - see what the model actually said.

        The default implementation captures plain text plus the ``content``
        field of any ``ReasoningResponseData``, dropping ``reasoning`` the
        way chat templates drop prior-turn thinking. When the whole reply
        carries only ``reasoning`` (a turn truncated mid-thinking, or the
        mock server's Qwen3-style output), the reasoning text is used as a
        fallback so FORK-mode DAG children still inherit a non-empty parent
        context. Endpoints whose responses carry structured fields beyond
        plain text (e.g. chat ``tool_calls`` / ``function_call``) should
        override this to preserve those fields verbatim by returning a Turn
        whose ``raw_messages`` re-renders as the same assistant message - that
        way ``build_messages`` extends them back into the wire body unchanged.

        Returns ``None`` when the record has no replayable assistant content
        (error response, empty body, etc.).
        """
        return self._build_assistant_turn_from_parsed(
            self.extract_response_data(record)
        )

    @staticmethod
    def _build_assistant_turn_from_parsed(
        parsed_responses: list[ParsedResponse],
    ) -> Turn | None:
        """Build the default text-only assistant turn from parsed responses."""
        answer_texts: list[str] = []
        reasoning_texts: list[str] = []
        for response in parsed_responses:
            if not response.data:
                continue
            if isinstance(response.data, ReasoningResponseData):
                if response.data.content:
                    answer_texts.append(response.data.content)
                if response.data.reasoning:
                    reasoning_texts.append(response.data.reasoning)
            else:
                answer_texts.append(response.data.get_text())
        # Decided once per reply, not per parsed response: a streamed reply
        # splits reasoning and answer across chunks, and replaying both glues
        # the thinking into the answer.
        resp_text = "".join(answer_texts) or "".join(reasoning_texts)
        if not resp_text:
            return None
        return Turn(role="assistant", texts=[Text(contents=[resp_text])])

    # -------------------------------------------------------------------------
    # Generic turn->messages building
    # -------------------------------------------------------------------------
    #
    # AIPerf's chat-like endpoints (``openai_chat``, ``openai_responses``, and
    # any plugin that emits a role/content message array) share a fixed
    # flatten-and-merge skeleton:
    #
    #   1. iterate ``request_info.turns`` in order
    #   2. if the turn carries ``raw_messages`` (author-provided OpenAI-shape
    #      entries - ``dag_jsonl``, ``mooncake_trace`` payload mode, weka
    #      delta-encoded traces, or a captured live assistant turn), splice
    #      them in verbatim - an empty list splices nothing
    #   3. only when ``raw_messages`` is None, synthesise a single
    #      role/content message from the structured ``Turn`` fields
    #      (``role``, ``texts``, ``images``, ``audios``, ``videos``).
    #
    # Only step 3 depends on the endpoint's wire shape - OpenAI chat uses
    # ``{"type": "text"}`` / ``{"type": "image_url"}`` parts, the Responses
    # API uses ``{"type": "input_text"}`` / ``{"type": "input_image"}``,
    # future plugins may use something else entirely. The iteration and
    # merge logic is universal, so it lives here; the part-rendering hooks
    # below are what endpoint subclasses override.
    #
    # Endpoints that don't emit a message array (``openai_completions``,
    # ``openai_embeddings``, rankings, image/video generation, raw payload
    # replay) simply never call ``build_messages`` - they format their
    # payload directly.

    DEFAULT_TURN_ROLE: str = "user"
    """Default role for a synthesised turn message when ``turn.role`` is None."""

    @staticmethod
    def _latest_turn_attr(turns: list[Turn], attr: str) -> Any:
        """Walk ``turns`` from the end and return the first non-None ``attr``.

        Used for conversation-level fields (``raw_tools``) that should reflect
        the most recent author intent. FORK-mode DAG children whose final turn
        does not redeclare these fields still inherit the parent's value,
        instead of silently losing it. Returns ``None`` when no turn carries it.
        """
        for turn in reversed(turns):
            value = getattr(turn, attr)
            if value is not None:
                return value
        return None

    def build_messages(self, turns: list[Turn]) -> list[dict[str, Any]]:
        """Flatten ``turns`` into a wire-ready role/content message array.

        Turns carrying ``raw_messages`` extend the array verbatim; turns
        with ``raw_messages=None`` render through ``_render_turn_message``.
        An explicit ``raw_messages=[]`` contributes nothing: it is the
        zero-new-message delta that delta-encoded trace sources emit when a
        turn adds no new context (weka's block-aligned pull-back), and
        synthesising a message for it would put ``content: []`` on the wire,
        which servers reject. The result is ``payload["messages"]`` for chat
        endpoints, ``payload["input"]`` for the Responses API, and any
        similar shape for plugins.

        When a turn sets ``reset_context=True``, any messages already
        accumulated from prior turns in this call are discarded before
        that turn's ``raw_messages`` is applied. This expresses a
        non-monotonic context change in delta-encoded conversations
        (e.g. weka's mid-segment LCP cut). The flag only applies when the
        turn carries ``raw_messages``.

        Does NOT prepend shared ``system_message`` or
        ``user_context_message`` - those live on ``RequestInfo`` and are
        placed wherever the endpoint's wire contract dictates (e.g. a
        leading ``system`` role in chat; a top-level ``instructions`` field
        in Responses). Callers handle that in their ``format_payload``.
        """
        return self._flatten_turns(turns)

    def _flatten_turns(
        self,
        turns: list[Turn],
        *,
        transform_raw_item: Callable[[dict[str, Any]], dict[str, Any] | None]
        | None = None,
        render_synthetic: Callable[[Turn], dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Shared flatten-and-merge skeleton for ``build_messages`` overrides.

        ``transform_raw_item`` maps each ``raw_messages`` item to its wire form
        or returns ``None`` to drop it; ``render_synthetic`` renders a turn whose
        ``raw_messages`` is None. Both default to identity /
        ``_render_turn_message``.
        """
        messages: list[dict[str, Any]] = []
        for turn in turns:
            if turn.raw_messages is not None:
                if turn.reset_context:
                    messages = []
                for item in turn.raw_messages:
                    wire_item = (
                        transform_raw_item(item)
                        if transform_raw_item is not None
                        else item
                    )
                    if wire_item is not None:
                        messages.append(wire_item)
                continue
            messages.append(
                render_synthetic(turn)
                if render_synthetic is not None
                else self._render_turn_message(turn)
            )
        return messages

    def _render_turn_message(self, turn: Turn) -> dict[str, Any]:
        """Render a single synthetic turn as a role/content message.

        Default emits chat-shape ``{"role": ..., "content": ...}``.
        Endpoints with a different envelope (e.g. Responses input items with
        additional fields) override this.
        """
        return {
            "role": turn.role or self.DEFAULT_TURN_ROLE,
            "content": self._render_turn_content(turn),
        }

    def _render_turn_content(self, turn: Turn) -> str | list[dict[str, Any]]:
        """Render the ``content`` side of a synthetic turn message.

        Single-text turns return the raw string (OpenAI Dynamo compatibility
        hotfix - some servers reject list-of-parts content when only one
        text is present). Multi-modal or multi-text turns return a list of
        content parts built via the ``_render_*_part`` hooks.

        Endpoints override the ``_render_*_part`` hooks to change content-
        part type names (e.g. ``text`` -> ``input_text`` for Responses API).
        """
        if (
            not Environment.ENDPOINT.FORCE_CONTENT_PARTS
            and len(turn.texts) == 1
            and len(turn.texts[0].contents) == 1
            and not turn.images
            and not turn.audios
            and not turn.videos
        ):
            return turn.texts[0].contents[0] or ""

        parts: list[dict[str, Any]] = []
        self._extend_parts(parts, turn.texts, self._render_text_part)
        self._extend_image_parts(parts, turn.images)
        self._extend_parts(parts, turn.audios, self._render_audio_part)
        self._extend_parts(parts, turn.videos, self._render_video_part)
        # An empty part list would serialise as ``content: []``, which servers
        # reject ("message content parts cannot be empty"). Degrade to the
        # empty string, matching the single-text fast path above.
        return parts or ""

    def _extend_image_parts(
        self, parts: list[dict[str, Any]], images: list[Image]
    ) -> None:
        """Append rendered image parts for each non-empty content string."""
        self._extend_parts(parts, images, self._render_image_part)

    @staticmethod
    def _extend_parts(
        parts: list[dict[str, Any]],
        media_items: list[Any],
        render_fn: Callable[[str], dict[str, Any]],
    ) -> None:
        """Append rendered parts for each non-empty content string in ``media_items``."""
        for media in media_items:
            for content in media.contents:
                if not content:
                    continue
                parts.append(render_fn(content))

    def _prepend_system_text(self, prefix: str, content: Any) -> Any:
        """Return ``content`` with ``prefix`` prepended, preserving its shape.

        System-message content is normally a plain string, but the chat and
        Responses schemas also permit a list of content parts; a raw-payload
        dataset may author either. Both branches join with
        ``SYSTEM_PROMPT_JOIN_SEP`` so the two shapes tokenize identically --
        servers that concatenate content parts would otherwise see the verbatim
        prompt run into the dataset's own text with no separator.

        The list branch renders through ``_render_text_part`` so each caller
        contributes its own part shape (``text`` for chat, ``input_text`` for
        Responses) without a shape table here. A single dict is treated as a
        one-part list. ``MessagesEndpoint`` does not use this helper: Anthropic's
        ``system`` is already a block list, so it prepends the prompt as its
        own block with no separator.

        Content of any other shape (a number, a nested structure the schema
        does not allow) cannot be preserved; it is dropped with a warning so a
        malformed dataset is visible rather than silently rewritten. Empty
        string content carries nothing to preserve and is not warned about.

        Returns a new object in both cases -- callers pass content that aliases
        reusable turn state.
        """
        if isinstance(content, dict):
            content = [content]
        if isinstance(content, list):
            return [
                self._render_text_part(prefix + SYSTEM_PROMPT_JOIN_SEP),
                *content,
            ]
        if isinstance(content, str):
            return f"{prefix}{SYSTEM_PROMPT_JOIN_SEP}{content}" if content else prefix
        if content is not None:
            self.warning(
                f"Dropping authored system content of unsupported type "
                f"{type(content).__name__} while merging the verbatim system "
                "prompt; expected str, dict, or list of content parts."
            )
        return prefix

    # --- Content-part hooks: override per endpoint to change type names ------

    def _render_text_part(self, text: str) -> dict[str, Any]:
        """Render one text content part. Default: OpenAI chat shape."""
        return {"type": "text", "text": text}

    def _render_image_part(self, url_or_data_uri: str) -> dict[str, Any]:
        """Render one image content part. Default: OpenAI chat shape."""
        return {"type": "image_url", "image_url": {"url": url_or_data_uri}}

    def _render_audio_part(self, format_and_b64: str) -> dict[str, Any]:
        """Render one audio content part. Default: OpenAI chat shape.

        Accepts either the internal ``"<fmt>,<b64>"`` Turn shape or a
        full ``data:audio/<fmt>;base64,<b64>`` URI; the URI prefix is
        stripped so ``format`` carries just ``"wav"`` etc. (most servers
        reject the full URI scheme as the format).
        """
        if "," not in format_and_b64:
            raise ValueError(
                f"audio content must be in the format 'format,b64_audio' "
                f"(got {format_and_b64[:40]!r}, length={len(format_and_b64)}); "
                f"pass either 'wav,<b64>' or a 'data:audio/<fmt>;base64,<b64>' URI"
            )
        if format_and_b64.startswith("data:audio/"):
            header, _, b64 = format_and_b64.partition(",")
            fmt = header[len("data:audio/") :].split(";", 1)[0] or "wav"
        else:
            fmt, b64 = format_and_b64.split(",", 1)
        return {"type": "input_audio", "input_audio": {"data": b64, "format": fmt}}

    def _render_video_part(self, url_or_data_uri: str) -> dict[str, Any]:
        """Render one video content part. Default: OpenAI chat shape."""
        return {"type": "video_url", "video_url": {"url": url_or_data_uri}}

    # --- Payload -> inputs extraction (single-pass read side) ----------------

    #: Content-part ``type`` values keyed by ``MediaType`` that this endpoint
    #: emits. ``extract_payload_inputs`` uses this map to dispatch each part
    #: it encounters to text / image / audio / video accumulators. Endpoints
    #: override by assigning a different dict (cheapest) or by subclassing
    #: ``extract_payload_inputs`` directly.
    PART_TYPES: ClassVar[dict[MediaType, set[str]]] = {
        MediaType.TEXT: {"text"},
        MediaType.IMAGE: {"image_url"},
        MediaType.AUDIO: {"input_audio"},
        MediaType.VIDEO: {"video_url"},
    }

    def extract_payload_inputs(self, payload: dict[str, Any]) -> ExtractedPayload:
        """Single-pass extraction of tokenisable text + media counts from a
        wire-ready payload.

        One ``orjson.loads`` plus one O(n) walk yields everything downstream
        consumes (ISL tokenisation via ``texts``; ``image_throughput`` /
        ``image_latency`` / ``num_images`` via ``image_count``; future
        audio/video metrics via the remaining counts).

        Default implementation covers every payload shape AIPerf emits
        today:

        - chat / Responses ``messages`` or ``input`` items arrays
          (dispatch each content part against ``PART_TYPES``)
        - completions ``prompt`` (string or list of strings)
        - embeddings ``input`` (string or list of strings)
        - rankings ``query`` + ``passages``
        - HuggingFace ``inputs``

        Endpoints with a non-standard payload shape (e.g. Responses API's
        top-level ``instructions``) override this method; endpoints that
        share a shape but emit different part type names just set
        ``PART_TYPES`` and inherit the walk.
        """
        from aiperf.endpoints.payload_extraction import extract_inputs

        return extract_inputs(payload, self.PART_TYPES)

    @staticmethod
    def make_text_response_data(text: str | None) -> TextResponseData | None:
        """Make a TextResponseData object from a string or return None if the text is empty."""
        return TextResponseData(text=text) if text else None

    def auto_detect_and_extract(self, json_obj: Any) -> BaseResponseData | None:
        """Optional utility: Auto-detect response type and extract relevant data.

        Tries to extract data in this order: embeddings, rankings, text.
        Endpoints can use this as a fallback or for flexible response handling.

        A JSON body is not necessarily an object: a top-level array (e.g. a
        reranker returning ``[{"index": 0, "score": 0.98}, ...]``) is valid
        JSON and reaches this method as a ``list``. Such values are routed
        through ``convert_to_response_data`` instead of the ``dict``-only
        probes below, which would raise ``AttributeError``.

        Args:
            json_obj: JSON response body

        Returns:
            Typed response data object or None if not found
        """
        if not isinstance(json_obj, dict):
            return self.convert_to_response_data(json_obj)

        if data := self.try_extract_embeddings(json_obj):
            return data

        if data := self.try_extract_rankings(json_obj):
            return data

        if data := self.try_extract_text(json_obj):
            return data

        return None

    def _base64_embedding_format(self) -> tuple[str, str]:
        """Return the requested base64 embedding element type and endianness.

        vLLM selects the element type with ``embed_dtype`` and the byte order with
        ``endianness``; NIM selects it with ``embedding_type``. Both arrive through
        the endpoint's extra inputs. vLLM's ``native`` is the server's byte order,
        read as little-endian, which x86 and Arm servers use.
        """
        return embedding_response_format(dict(self.model_endpoint.endpoint.extra or ()))

    def _extract_openai_embeddings(
        self, data: list[Any], embedding_format: tuple[str, str] | None = None
    ) -> EmbeddingResponseData | None:
        embeddings = []
        for item in data:
            if (
                not isinstance(item, dict)
                or (embedding := item.get("embedding")) is None
            ):
                continue
            if isinstance(embedding, str):
                embedding_format = embedding_format or self._base64_embedding_format()
                embedding = _decode_base64_embedding(embedding, *embedding_format)
            embeddings.append(embedding)
        return EmbeddingResponseData(embeddings=embeddings) if embeddings else None

    def try_extract_embeddings(
        self, json_obj: dict, embedding_format: tuple[str, str] | None = None
    ) -> EmbeddingResponseData | None:
        """Optional utility: Try to extract embeddings from common response formats.

        Supports:
        - OpenAI format: {"data": [{"embedding": [...], "object": "embedding"}, ...]}
        - Simple formats: {"embeddings": [[...], ...]} or {"embedding": [...]}

        Args:
            json_obj: JSON response object

        Returns:
            EmbeddingResponseData with extracted embeddings or None if not found
        """
        data = json_obj.get("data")
        if (
            isinstance(data, list)
            and data
            and isinstance(data[0], dict)
            and data[0].get("object") == "embedding"
            and (parsed := self._extract_openai_embeddings(data, embedding_format))
            is not None
        ):
            return parsed

        for field in ("embeddings", "embedding"):
            value = json_obj.get(field)
            if not (isinstance(value, list) and value):
                continue
            if isinstance(value[0], int | float):
                return EmbeddingResponseData(embeddings=[value])
            if isinstance(value[0], list):
                return EmbeddingResponseData(embeddings=value)

        return None

    def try_extract_rankings(self, json_obj: dict) -> RankingsResponseData | None:
        """Optional utility: Try to extract rankings from common response formats.

        Supports formats with "rankings" or "results" fields containing a list.

        Args:
            json_obj: JSON response object

        Returns:
            RankingsResponseData with extracted rankings or None if not found
        """
        for field in ("rankings", "results"):
            value = json_obj.get(field)
            if isinstance(value, list):
                return RankingsResponseData(rankings=value)
        return None

    def try_extract_text(self, json_obj: dict) -> TextResponseData | None:
        """Optional utility: Try to extract text from common response formats.

        Supports:
        - Simple fields: text, content, response, output, result
        - List of strings (joined without separator): {"text": ["A", "B", "C"]} -> "ABC"
        - OpenAI completions: {"choices": [{"text": "..."}]}
        - OpenAI chat (non-streaming): {"choices": [{"message": {"content": "..."}}]}
        - OpenAI chat (streaming): {"choices": [{"delta": {"content": "..."}}]}

        Args:
            json_obj: JSON response object

        Returns:
            TextResponseData with extracted text or None if not found
        """
        for field in ("text", "content", "response", "output", "result"):
            value = json_obj.get(field)
            if isinstance(value, str):
                return self.make_text_response_data(value)
            if (
                isinstance(value, list)
                and value
                and all(isinstance(item, str) for item in value)
            ):
                return self.make_text_response_data("".join(value))

        choices = json_obj.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0]
            if text := choice.get("text"):
                return self.make_text_response_data(text)
            # Non-streaming chat format
            message = choice.get("message")
            if message and (content := message.get("content")):
                return self.make_text_response_data(content)
            # Streaming chat format (delta)
            delta = choice.get("delta")
            if delta and (content := delta.get("content")):
                return self.make_text_response_data(content)

        return None

    def convert_to_response_data(self, value: Any) -> BaseResponseData | None:
        """Optional utility: Convert extracted value to appropriate response data type.

        Automatically determines the type based on the value structure:
        - list[list[float]] or list[float] -> EmbeddingResponseData
        - list[dict] -> RankingsResponseData
        - str -> TextResponseData

        Args:
            value: Extracted value from response

        Returns:
            Typed response data or None if conversion not possible
        """
        if value is None:
            return None

        if isinstance(value, list) and value:
            first = value[0]
            if isinstance(first, list) and first and isinstance(first[0], int | float):
                return EmbeddingResponseData(embeddings=value)
            if isinstance(first, int | float):
                return EmbeddingResponseData(embeddings=[value])
            if isinstance(first, dict):
                return RankingsResponseData(rankings=value)

        if isinstance(value, str):
            return self.make_text_response_data(value)

        return None

    def extract_named_contents(
        self,
        content_items: list[Media],
    ) -> tuple[list[str], dict[str, list[str]]]:
        """Extract contents and organize by name.

        Args:
            content_items: List of content items (texts, images, audios, videos)

        Returns:
            Tuple of (all_contents, contents_by_name)
        """
        all_contents = []
        by_name: dict[str, list[str]] = {}

        for item in content_items:
            if not item.contents:
                continue
            all_contents.extend(item.contents)
            if item.name:
                by_name.setdefault(item.name, []).extend(item.contents)

        return all_contents, by_name
