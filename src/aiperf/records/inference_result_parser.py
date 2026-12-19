# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import time
from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import orjson

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.enums import ExportLevel
from aiperf.common.hooks import on_init
from aiperf.common.mixins import CommunicationMixin
from aiperf.common.models import (
    ErrorDetails,
    ExtractedPayload,
    MediaCounts,
    ParsedResponse,
    ParsedResponseRecord,
    RequestRecord,
    SpecDecodeAcceptanceRecord,
)
from aiperf.common.models.model_endpoint_info import ModelEndpointInfo
from aiperf.common.models.record_models import (
    ReasoningResponseData,
    TokenCounts,
    ToolCallResponseData,
    find_last_non_empty_usage,
    first_content_chunk_completion_tokens,
)
from aiperf.common.scenario import is_context_overflow_response
from aiperf.common.tokenizer import Tokenizer
from aiperf.endpoints.openai_chat import ChatEndpoint
from aiperf.plugin import plugins
from aiperf.plugin.enums import EndpointType, PluginType
from aiperf.records.payload_retention import resolve_disable_tokenization

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun
    from aiperf.spec_decode.protocols import SpecDecodeAdapterProtocol


# ``_extract_spec_decode_acceptance`` is a staticmethod, so it cannot use the
# instance logger CommunicationMixin provides.
_logger = AIPerfLogger(__name__)


def _warn_once(warned: set[str] | None, key: str, message: Callable[[], str]) -> None:
    """Warn on a detection problem's first occurrence in a run, debug after.

    Ambiguity and a raising adapter come from the installed adapters, not from
    any one response, so they recur on every record. ``warned`` is the parser's
    per-run memory of what it has already reported; ``None`` warns every time.
    """
    if warned is None:
        _logger.warning(message)
        return
    if key in warned:
        _logger.debug(message)
        return
    warned.add(key)
    _logger.warning(
        lambda: f"{message()} (further occurrences this run are logged at debug)"
    )


def _claims_request(
    adapter: type["SpecDecodeAdapterProtocol"],
    responses: list[ParsedResponse],
    with_stats: list[ParsedResponse],
) -> bool:
    """Return True when ``adapter`` can read this request's spec-decode payloads.

    ``with_stats`` is the non-empty subset of ``responses`` carrying a payload.
    Several payloads are claimable only by an adapter that declares them running
    totals, and only when it recognizes each one: a foreign payload among them
    means they are not all one engine's totals.
    """
    if len(with_stats) == 1:
        return adapter.can_adapt(responses)
    return getattr(adapter, "collapses_cumulative_stream", False) and all(
        adapter.can_adapt([response]) for response in with_stats
    )


# TODO: Should we create non-tokenizer based parsers?
class InferenceResultParser(CommunicationMixin):
    """InferenceResultParser is responsible for parsing the inference results."""

    def __init__(
        self,
        run: "BenchmarkRun",
    ) -> None:
        super().__init__(
            run=run,
        )
        self.tokenizers: dict[str, Tokenizer] = {}
        # Spec-decode detection problems already warned about this run; see
        # _warn_once.
        self._spec_decode_warned: set[str] = set()
        self.tokenizer_lock: asyncio.Lock = asyncio.Lock()
        # Pod-local tokenizer bundles advertised by the WorkerGroupManager.
        # Populated in Kubernetes; empty elsewhere, where the configured name
        # is loaded directly.
        self._tokenizer_bundles: dict[str, str] = {}
        self.model_endpoint: ModelEndpointInfo = ModelEndpointInfo.from_run(run)
        EndpointClass = plugins.get_class(
            PluginType.ENDPOINT, self.model_endpoint.endpoint.type
        )
        self.endpoint = EndpointClass(model_endpoint=self.model_endpoint)
        endpoint_meta = plugins.get_endpoint_metadata(self.model_endpoint.endpoint.type)
        # Single source of truth shared with the worker's payload-strip
        # auto-detector (resolve_strip_record_payload_bytes -> this helper), so
        # the parser's ISL path and the worker's payload retention can never
        # disagree about whether client-side tokenization runs.
        self.disable_tokenization: bool = resolve_disable_tokenization(
            run.cfg, endpoint_meta
        )
        self.debug(
            lambda: (
                f"Created endpoint for {self.model_endpoint.endpoint.type}, "
                f"class: {self.endpoint.__class__.__name__}"
            ),
        )

    @on_init
    async def _initialize(self) -> None:
        """Initialize inference result parser-specific components."""
        self.debug("Initializing inference result parser")

    async def configure(self) -> None:
        """Configure the tokenizers."""
        if self.disable_tokenization:
            self.info(
                "Tokenization is disabled for this endpoint, skipping tokenizer configuration"
            )
            return

        tokenizer_config = self.run.cfg.tokenizer
        self.info(
            f"Configuring tokenizers for inference result parser (resolve_alias: {tokenizer_config.should_resolve_alias})"
        )
        begin = time.perf_counter()
        async with self.tokenizer_lock:
            self.tokenizers = {}
            for model in self.model_endpoint.models.models:
                self.tokenizers[model.name] = await asyncio.to_thread(
                    Tokenizer.from_pretrained,
                    self._tokenizer_source(
                        model.name,
                        tokenizer_config.get_tokenizer_name_for_model(model.name),
                    ),
                    trust_remote_code=tokenizer_config.trust_remote_code,
                    revision=tokenizer_config.revision,
                    resolve_alias=tokenizer_config.should_resolve_alias,
                )

        duration = time.perf_counter() - begin
        tokenizer_info = {
            model: {
                "class": tokenizer._tokenizer.__class__.__name__,
                "name_or_path": getattr(tokenizer._tokenizer, "name_or_path", ""),
            }
            for model, tokenizer in self.tokenizers.items()
        }
        self.info(f"Initialized tokenizers: {tokenizer_info} in {duration:.2f} seconds")

    def _tokenizer_source(self, model: str, configured_name: str) -> str:
        """Prefer a bundle the WorkerGroupManager already downloaded for this pod.

        Every record processor in a pod would otherwise fetch the same
        tokenizer from the hub independently -- N duplicate downloads, and a
        hard failure where the WGM's copy is the only obtainable one
        (air-gapped clusters, gated repos).

        The WGM keys bundles by *tokenizer* name (``_unique_tokenizer_names``:
        explicit ``cfg.tokenizer.name`` when set, otherwise the model names),
        so the resolved name is the primary key. Model name is tried second
        because alias resolution can make ``configured_name`` differ from the
        model name the WGM used when no explicit tokenizer was configured.
        """
        return (
            self._tokenizer_bundles.get(configured_name)
            or self._tokenizer_bundles.get(model)
            or configured_name
        )

    async def get_tokenizer(self, model: str) -> Tokenizer:
        """Get the tokenizer for a given model or create it if it doesn't exist."""
        async with self.tokenizer_lock:
            if model not in self.tokenizers:
                tokenizer_config = self.run.cfg.tokenizer
                self.tokenizers[model] = await asyncio.to_thread(
                    Tokenizer.from_pretrained,
                    self._tokenizer_source(
                        model, tokenizer_config.get_tokenizer_name_for_model(model)
                    ),
                    trust_remote_code=tokenizer_config.trust_remote_code,
                    revision=tokenizer_config.revision,
                    resolve_alias=tokenizer_config.should_resolve_alias,
                )
            return self.tokenizers[model]

    async def parse_request_record(
        self, request_record: RequestRecord
    ) -> ParsedResponseRecord:
        """Handle an inference results message.

        Single-pass payload extraction: decode ``payload_bytes`` once, run it
        through the endpoint's ``extract_payload_inputs`` hook to yield
        tokenisable text + multimodal counts, then feed both into downstream
        scoring (ISL tokeniser + ``MediaCounts`` on the returned
        ``ParsedResponseRecord``). Consumers of the parsed record never re-parse
        ``payload_bytes`` -- the metric classes read ``token_counts`` and
        ``media_counts`` directly.
        """
        request_info = request_record.request_info
        self.trace_or_debug(
            lambda: f"Received inference results message: {request_record}",
            lambda: (
                f"Received inference results for credit '{request_info.credit_num}' (id: {request_info.x_request_id})"
                if request_info
                else "Received inference results (no request_info)"
            ),
        )

        # Make sure any invalid request records are converted to error records for combined processing.
        request_record.create_error_from_invalid()

        # Classify context-overflow errors per InferenceX AgentX RFC section 7.
        # Runs unconditionally (cheap substring scan, allowlist-driven) so the
        # ``context_overflow_count`` metric can aggregate even outside scenario
        # mode -- useful for diagnostics. The boolean is consumed by
        # ``ContextOverflowCountMetric`` via ``record.request.context_overflow``.
        if request_record.has_error and request_record.error is not None:
            try:
                request_record.context_overflow = is_context_overflow_response(
                    body=request_record.error.message,
                )
            except Exception:
                request_record.context_overflow = False

        # One payload decode + walk per record, shared by the ISL tokeniser and
        # the MediaCounts builder. Both valid and error records go through this.
        inputs = self._extract_payload_inputs_for_record(request_record)
        media_counts = (
            MediaCounts(
                images=inputs.image_count,
                audios=inputs.audio_count,
                videos=inputs.video_count,
            )
            if inputs is not None
            else MediaCounts()
        )

        if request_record.has_error:
            # Even for error records, compute input token count if possible
            input_token_count = None
            if not self.disable_tokenization:
                # Suppress exceptions during token counting for error records to avoid masking the original error.
                # If token counting fails, we still return the error record with token_counts.input=None.
                with suppress(Exception):
                    input_token_count = await self.compute_input_token_count(
                        request_record, inputs=inputs
                    )

            return ParsedResponseRecord(
                request=request_record,
                responses=[],
                token_counts=TokenCounts(
                    input=input_token_count,
                ),
                media_counts=media_counts,
            )

        else:
            try:
                raw_response_count = len(request_record.responses)
                record = await self.process_valid_record(
                    request_record, inputs=inputs, media_counts=media_counts
                )

                # Check if the parsed record is actually valid (e.g., has content responses)
                record.create_error_from_invalid()

                if record.has_error:
                    # Parsed record was invalid, return as error record
                    return ParsedResponseRecord(
                        request=record.request,
                        responses=[],
                        token_counts=TokenCounts(
                            input=record.token_counts.input
                            if record.token_counts
                            else None
                        ),
                        media_counts=media_counts,
                    )
                else:
                    # Success path: valid record with no errors
                    self.debug(
                        lambda: (
                            f"Received {raw_response_count} response packet(s), token counts: {record.token_counts}"
                        )
                    )
                    return record

            except Exception as e:
                # TODO: We should add an ErrorDetails to the response record and not the request record.
                self.exception(f"Error processing valid record: {e}")
                request_record.error = ErrorDetails.from_exception(e)
                input_token_count = None

                if not self.disable_tokenization:
                    # Suppress exceptions during token counting for error records to avoid masking the original error.
                    # If token counting fails, we still return the error record with token_counts.input=None.
                    with suppress(Exception):
                        input_token_count = await self.compute_input_token_count(
                            request_record, inputs=inputs
                        )

                return ParsedResponseRecord(
                    request=request_record,
                    responses=[],
                    token_counts=TokenCounts(
                        input=input_token_count,
                    ),
                    media_counts=media_counts,
                )

    def _extract_payload_inputs_for_record(
        self, request_record: RequestRecord
    ) -> ExtractedPayload | None:
        """Decode ``request_info.payload_bytes`` once and hand it to the
        endpoint's single-pass extractor.

        ``payload_bytes`` is the canonical wire body, always JSON-encoded by
        ``inference_client`` (even for multipart endpoints, whose dict is
        ``orjson.dumps``-ed onto ``payload_bytes`` before the FormData is built).
        Returns ``None`` when the payload is absent or not a JSON object --
        callers then treat ISL as unavailable and use zero-valued
        ``MediaCounts``.
        """
        request_info = request_record.request_info
        if request_info is None or not request_info.payload_bytes:
            return None
        try:
            payload = orjson.loads(request_info.payload_bytes)
        except orjson.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        return self.endpoint.extract_payload_inputs(payload)

    async def process_valid_record(
        self,
        request_record: RequestRecord,
        *,
        inputs: ExtractedPayload | None = None,
        media_counts: MediaCounts | None = None,
    ) -> ParsedResponseRecord:
        """Process a valid request record.

        ``inputs`` and ``media_counts`` are passed through from
        ``parse_request_record`` (single payload decode shared with the token
        counter). When called directly (tests, other entry points) both default
        to ``None`` and the tokeniser falls back to a per-call decode.
        """
        if request_record.model_name is None:
            self.warning(
                lambda: (
                    f"Model name is None, unable to process record: {request_record}"
                )
            )
            return ParsedResponseRecord(
                request=request_record,
                responses=[],
                media_counts=media_counts or MediaCounts(),
            )

        ctx = request_record.request_info
        if inputs is not None:
            num_choices = inputs.num_choices
        else:
            num_choices = ctx.num_choices if ctx is not None else None
        use_server_tokens = self.run.cfg.endpoint.use_server_token_count
        token_groups = None
        if (
            not use_server_tokens
            and not self.disable_tokenization
            and num_choices is not None
            and num_choices > 1
            and request_record.responses
            and isinstance(self.endpoint, ChatEndpoint)
            and self.endpoint.model_endpoint.endpoint.type == EndpointType.CHAT
        ):
            resp, token_groups = self.endpoint.extract_response_data_with_token_groups(
                request_record
            )
        else:
            resp = self.endpoint.extract_response_data(request_record)

        # Free the raw responses list after extraction.
        # Skip when RAW export needs the original responses for serialization.
        if self.run.cfg.artifacts.export_level != ExportLevel.RAW:
            request_record.responses = None

        # Compute token counts based on configuration
        if use_server_tokens:
            token_counts = await self._compute_server_token_counts(resp)
        elif not self.disable_tokenization:
            token_counts = await self._compute_client_side_token_counts(
                request_record, resp, inputs=inputs, token_groups=token_groups
            )
        else:
            token_counts = TokenCounts()

        spec_decode_acceptance = self._extract_spec_decode_acceptance(
            resp, self._spec_decode_warned, num_choices=num_choices
        )
        # A record exists only for a request that speculated. vLLM sends a
        # payload even when no verify step ran (max_tokens: 1, EOS first, an
        # NGram drafter that never matched) while TensorRT-LLM sends none;
        # counting it would add AL 1.0 / rate 0% to the per-request means. The
        # flag keeps the request countable, so "never speculated" stays
        # distinguishable from "spec decode off".
        spec_decode_zero_step = (
            spec_decode_acceptance is not None
            and spec_decode_acceptance.num_spec_steps == 0
        )
        if spec_decode_zero_step:
            engine = spec_decode_acceptance.engine
            self.debug(
                lambda: f"Dropping zero-step {engine} spec-decode record: "
                "the request never ran a verify step"
            )
            spec_decode_acceptance = None

        return ParsedResponseRecord(
            request=request_record,
            responses=resp,
            token_counts=token_counts,
            media_counts=media_counts or MediaCounts(),
            spec_decode_acceptance=spec_decode_acceptance,
            spec_decode_zero_step=spec_decode_zero_step,
        )

    @staticmethod
    def _extract_spec_decode_acceptance(
        responses: list[ParsedResponse],
        warned: set[str] | None = None,
        *,
        num_choices: int | None = None,
    ) -> SpecDecodeAcceptanceRecord | None:
        """Build the engine-neutral acceptance record via adapter auto-detection.

        Fast-paths out when no response carried a spec-decode payload (spec
        decode off, or no verify steps) so the plugin walk only runs for records
        that actually have stats. Otherwise walks registered adapters in
        priority order and uses the first whose ``can_adapt`` recognizes the
        payload -- mirroring custom-dataset-loader auto-detection.

        Returns zero-step records as adapted; ``process_valid_record`` drops
        them engine-neutrally, so no adapter has to repeat that rule.

        Suppresses the record for any request that generates more than one
        sequence: the per-request record can't attribute request-level
        ``completion_tokens`` to a single sequence, so a mixed record is worse
        than none. ``num_choices`` counts every sequence the request generates
        (``n`` times the number of batched completions prompts; None when
        unknown) and is the primary guard -- a sibling that never drafted
        carries no payload, and SGLang reports only the first prompt's details
        for a batched ``n = 1`` request, so counting payloads alone would let
        either through with one.
        More than one response carrying stats is still refused as a backstop
        for callers without the request. The exception is an adapter that sets
        ``collapses_cumulative_stream``, whose payloads are running totals of one
        sequence; it applies only when the request is known to have one.

        Counts payloads by truthiness (not ``is not None``) to match the
        adapter's ``find_spec_decode_payload``: an empty ``{}`` is treated as
        absent at both sites, so it never spuriously trips the n > 1 guard.

        Collects every match rather than returning on the first, so a payload
        two adapters both claim is a reported error and a dropped record instead
        of whichever adapter ``iter_all`` happened to reach first. That order is
        ``plugins.yaml`` declaration order -- ``priority`` only resolves
        conflicts between plugins registering the same name -- so first-match
        would silently make YAML line order decide which engine a record is
        attributed to.
        """
        if num_choices is not None and num_choices > 1:
            return None
        with_stats = [r for r in responses if r.spec_decode_stats]
        if not with_stats or (len(with_stats) > 1 and num_choices is None):
            return None
        matches = []
        for entry, AdapterClass in plugins.iter_all(PluginType.SPEC_DECODE_ADAPTER):
            try:
                if _claims_request(AdapterClass, responses, with_stats):
                    matches.append(AdapterClass)
            except Exception as e:  # noqa: BLE001 - one bad plugin must not fail the record
                # ``can_adapt`` is a third-party plugin callback: the protocol
                # asks for it to be cheap and side-effect free but cannot stop
                # an implementation from raising. Isolating each call keeps one
                # bad adapter from failing the whole record and from hiding
                # every adapter registered after it.
                error = e
                _warn_once(
                    warned,
                    f"raised:{entry.name}",
                    lambda name=entry.name,
                    error=error: f"Spec-decode adapter {name!r} raised during "
                    f"detection; skipping it: {error!r}",
                )
        if len(matches) > 1:
            # Always a bug in AIPerf's own signatures, not in the payload: two
            # adapters cannot both be right about which engine produced it.
            claimants = sorted(a.__name__ for a in matches)
            _warn_once(
                warned,
                f"ambiguous:{','.join(claimants)}",
                lambda: f"Ambiguous spec-decode payload claimed by {claimants}; "
                "dropping record",
            )
            return None
        if not matches:
            # A payload is present -- the guard above returned otherwise -- yet
            # no adapter claimed it. Either an engine changed its wire format,
            # this run targets an engine AIPerf has no adapter for, or several
            # chunks carry payloads that are not one engine's running totals.
            # Debug rather than warning: on an unsupported engine it would fire
            # for every record in the run.
            _logger.debug(
                lambda: f"{len(with_stats)} spec-decode payload(s) present but "
                f"claimed by no adapter; first: {with_stats[0].spec_decode_stats!r}"
            )
            return None
        return matches[0].adapt(responses)

    async def compute_input_token_count(
        self,
        request_record: RequestRecord,
        *,
        inputs: ExtractedPayload | None = None,
    ) -> int | None:
        """Compute the number of input (prompt) tokens for a request record.

        Source of truth is ``request_info.payload_bytes`` -- the exact JSON the
        endpoint sent on the wire -- decoded once and walked by
        ``extract_payload_inputs`` into tokenisable ``texts`` (plus a chat-shape
        ``messages`` view and any ``pretokenised_token_count``). ``turns`` are
        never read here: on the payload-bytes fast path they are a content-free
        stub, and the canonical body is the bytes.

        ``system_message`` / ``user_context_message`` are NOT added here -- the
        endpoint's ``format_payload`` already inlined them into ``payload_bytes``,
        so re-adding would double-count.

        When ``--apply-chat-template`` is set AND the payload carries a chat
        ``messages`` array AND the HF tokenizer has a chat template, the templated
        count (role/header wrapping + generation prompt) is returned; otherwise
        the bare ``texts`` are encoded with a space separator. Any
        ``pretokenised_token_count`` (e.g. token-id embeddings input) is added on
        top. Returns ``None`` when no ``payload_bytes`` is available or the
        endpoint reports nothing tokenisable.
        """
        if inputs is None:
            inputs = self._extract_payload_inputs_for_record(request_record)

        if inputs is None:
            if not (
                request_record.request_info
                and request_record.request_info.payload_bytes
            ):
                self.warning(
                    "payload_bytes not set on request_info; cannot compute "
                    "input token count"
                )
            return None

        pretokenised = inputs.pretokenised_token_count

        tokenizer = None
        # Chat-template path: count role/template wrapping when the user opted in
        # and the payload is chat-shaped. Runs even when ``texts`` is empty (e.g.
        # an image-only message still contributes role/header tokens).
        tokenizer_cfg = self.run.cfg.tokenizer
        if (
            inputs.messages
            and tokenizer_cfg is not None
            and tokenizer_cfg.apply_chat_template
        ):
            tokenizer = await self.get_tokenizer(request_record.model_name)
            templated = await self._compute_chat_template_token_count(
                tokenizer, inputs.messages
            )
            if templated is not None:
                tool_count = await self._compute_tool_texts_token_count(
                    tokenizer, inputs
                )
                return templated + tool_count + pretokenised

        # Bare-text path: join the extracted texts with a space separator.
        if inputs.texts:
            if tokenizer is None:
                tokenizer = await self.get_tokenizer(request_record.model_name)
            text_count = await self._compute_token_count(
                tokenizer, inputs.texts, separator=" "
            )
            if text_count is not None:
                return text_count + pretokenised

        # Pure pre-tokenised input (e.g. token-id embeddings) carries no text.
        return pretokenised if pretokenised > 0 else None

    async def _compute_tool_texts_token_count(
        self, tokenizer: Tokenizer, inputs: ExtractedPayload
    ) -> int:
        """Count tool-derived text on top of the chat-template count.

        Tool text (replayed ``tool_calls`` / ``function_call`` items and
        ``tools`` schemas) is absent from the role/content ``messages`` view,
        so the chat-template path must tokenise it separately; the bare-text
        path already covers it via ``texts``.
        """
        return (
            await self._compute_token_count(tokenizer, inputs.tool_texts, separator=" ")
            or 0
        )

    async def _compute_chat_template_token_count(
        self,
        tokenizer: Tokenizer,
        messages: list[dict[str, Any]],
    ) -> int | None:
        """Tokenize ``messages`` through the HF tokenizer's chat template.

        ``messages`` is the chat-shape view produced by ``extract_payload_inputs``
        from the wire ``payload_bytes`` -- so the count reflects exactly what the
        server tokenizes (role/header wrapping + generation prompt) rather than a
        re-render of ``turns``. ``add_generation_prompt=True`` mirrors the server
        begin-generation suffix. Returns ``None`` (caller falls back to bare-text
        encoding) when the tokenizer has no chat template configured, is not
        HF-backed, or rendering fails.
        """
        inner = getattr(tokenizer, "_tokenizer", None)
        apply = getattr(inner, "apply_chat_template", None)
        if apply is None or not messages:
            return None
        # Short-circuit HF tokenizers that explicitly carry no chat template.
        if getattr(inner, "chat_template", "_unset") is None:
            return None
        try:
            tokens = await asyncio.to_thread(
                apply,
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )
        except Exception as exc:  # noqa: BLE001 - best-effort; fall back to bare encode
            self.debug(
                lambda exc=exc: (
                    f"Chat-template tokenization unavailable, "
                    f"falling back to bare-text encode: {exc!r}"
                )
            )
            return None
        if not isinstance(tokens, list):
            return None
        return len(tokens)

    async def _compute_server_token_counts(
        self, responses: list[ParsedResponse]
    ) -> TokenCounts:
        """Compute token counts using server-provided usage fields.

        Walks `responses` ONCE to find the last chunk with usage and reads
        all token counts from that single Usage. This guarantees the input,
        reasoning, and output counts are mutually consistent (all from the
        same chunk), and it avoids three redundant walks of the same list.

        Args:
            responses: List of parsed responses from the server

        Returns:
            TokenCounts populated with server-reported values. All fields
            are None if no chunk had usage at all.
        """
        usage = find_last_non_empty_usage(responses)
        if usage is None:
            input_token_count = None
            reasoning_token_count = None
            output_token_count = None
        else:
            input_token_count = usage.prompt_tokens
            reasoning_token_count = usage.reasoning_tokens
            output_token_count = self._server_output_minus_reasoning(
                usage.completion_tokens, reasoning_token_count
            )

        # Only read the first content chunk's count when the user opted into
        # per-chunk usage. Otherwise a server that volunteers usage on a
        # content-bearing chunk would change (or delete) inter-token latency with
        # no flag set -- the opt-in contract the docs describe must be enforced
        # here, not just at payload-injection time.
        first_chunk_tokens = (
            first_content_chunk_completion_tokens(responses)
            if self.run.cfg.endpoint.per_chunk_usage
            else None
        )
        token_counts = TokenCounts(
            input=input_token_count,
            reasoning=reasoning_token_count,
            output=output_token_count,
            first_content_chunk_tokens=first_chunk_tokens,
        )

        # Warn if server provided no usage information
        if (
            token_counts.input is None
            and token_counts.output is None
            and token_counts.reasoning is None
        ):
            self.warning(
                "Server did not provide token usage information. Token count metrics will be unavailable. "
                "Verify that your API endpoint supports usage reporting (stream_options are automatically configured for OpenAI-compatible endpoints)."
            )

        return token_counts

    def _server_output_minus_reasoning(
        self,
        completion_tokens: int | None,
        reasoning_token_count: int | None,
    ) -> int | None:
        """Return server-reported output tokens with reasoning subtracted out.

        The server's `completion_tokens` includes both reasoning and output;
        we subtract reasoning_tokens to match the client-side semantic of
        "output tokens" (text the user sees). Clamps to 0 if the subtraction
        would go negative (server reported inconsistent counts).
        """
        if completion_tokens is None:
            return None
        reasoning = reasoning_token_count or 0
        result = completion_tokens - reasoning
        if result < 0:
            self.warning(
                f"Server reported inconsistent token counts: completion_tokens={completion_tokens}, "
                f"reasoning_tokens={reasoning}. Clamping output tokens to 0."
            )
            return 0
        return result

    def _parse_output_and_reasoning_texts(
        self, responses: list[ParsedResponse]
    ) -> tuple[list[str], list[str]]:
        """Parse all the output and reasoning texts from the responses.

        Args:
            responses: List of parsed responses from the server

        Returns:
            Tuple of lists of output and reasoning texts
        """
        output_texts: list[str] = []
        reasoning_texts: list[str] = []
        for response in responses:
            if not response.data:
                continue
            if isinstance(response.data, ReasoningResponseData):
                if response.data.reasoning:
                    reasoning_texts.append(response.data.reasoning)
                if response.data.content:
                    output_texts.append(response.data.content)
            elif isinstance(response.data, ToolCallResponseData):
                output_texts.append(response.data.tool_call_text)
            else:
                output_texts.append(response.data.get_text())

        return output_texts, reasoning_texts

    async def _compute_token_count(
        self, tokenizer: Tokenizer, texts: list[str], separator: str = ""
    ) -> int | None:
        """Compute the number of tokens in the texts by joining them with an optional separator (default none) and encoding with the tokenizer.

        Args:
            tokenizer: The tokenizer to use
            texts: List of texts to compute the token count for
            separator: The separator to use between the texts

        Returns:
            The number of tokens in the texts, or None if the texts are empty
        """
        if not texts:
            return None
        text = separator.join(texts)
        tokens = await asyncio.to_thread(tokenizer.encode, text)
        return len(tokens)

    async def _compute_client_side_token_counts(
        self,
        request_record: RequestRecord,
        responses: list[ParsedResponse],
        *,
        inputs: ExtractedPayload | None = None,
        token_groups: list[list[ParsedResponse]] | None = None,
    ) -> TokenCounts:
        """Compute token counts using client-side tokenization.

        Args:
            request_record: The request record containing input data
            responses: List of parsed responses from the server
            inputs: Pre-extracted payload inputs shared with the media-counts
                path in ``parse_request_record`` (single payload decode).
                ``None`` triggers a fresh decode inside
                ``compute_input_token_count``.

        Returns:
            TokenCounts populated with client-side tokenized values
        """
        input_token_count = await self.compute_input_token_count(
            request_record, inputs=inputs
        )

        tokenizer = await self.get_tokenizer(request_record.model_name)
        output_token_count = reasoning_token_count = None
        # Separate generated sequences have independent tokenization boundaries.
        for group in token_groups if token_groups is not None else [responses]:
            output_texts, reasoning_texts = self._parse_output_and_reasoning_texts(
                group
            )
            output = await self._compute_token_count(tokenizer, output_texts)
            reasoning = await self._compute_token_count(tokenizer, reasoning_texts)
            if output is not None:
                output_token_count = (output_token_count or 0) + output
            if reasoning is not None:
                reasoning_token_count = (reasoning_token_count or 0) + reasoning

        return TokenCounts(
            input=input_token_count,
            reasoning=reasoning_token_count,
            output=output_token_count,
        )
