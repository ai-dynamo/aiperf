# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from aiperf.common.models import (
    InferenceServerResponse,
    ParsedResponse,
    RequestRecord,
    Turn,
)
from aiperf.common.types import JsonObject
from aiperf.endpoints.openai_chat import ChatEndpoint


class ChatEmbeddingsEndpoint(ChatEndpoint):
    """Chat-style embeddings endpoint for vLLM multimodal embedding models.

    Required for vLLM as it is the only way to obtain multimodal embeddings.
    Uses chat messages format for requests but parses embeddings responses.
    """

    def process_responses(
        self, record: RequestRecord, *, capture_assistant_turn: bool
    ) -> tuple[list[ParsedResponse], Turn | None]:
        return self.extract_response_data(record), None

    def _parse_embedding_response(
        self,
        response: InferenceServerResponse,
        *,
        embedding_format: tuple[str, str] | None = None,
    ) -> ParsedResponse | None:
        json_obj = response.get_json()
        if not json_obj:
            return None
        return self._parse_json_response(response.perf_ns, json_obj, embedding_format)

    def _parse_json_response(
        self,
        perf_ns: int,
        json_obj: JsonObject,
        embedding_format: tuple[str, str] | None = None,
    ) -> ParsedResponse | None:
        data = self.try_extract_embeddings(json_obj, embedding_format)
        if data:
            usage = json_obj.get("usage")
            return ParsedResponse(
                perf_ns=perf_ns,
                data=data,
                usage=(usage or None) if isinstance(usage, dict) else None,
            )
        return None
