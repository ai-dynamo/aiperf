# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible complete-response PCM/WAV speech generation."""

import io
import wave
from typing import Any

from aiperf.common.models import (
    AudioResponseData,
    BinaryResponse,
    InferenceServerResponse,
    ParsedResponse,
    RequestInfo,
)
from aiperf.config.endpoint import validate_speech_output_options
from aiperf.endpoints.base_endpoint import BaseEndpoint

_WAV_TYPES = {"audio/wav", "audio/wave", "audio/x-wav", "audio/vnd.wave"}


class SpeechEndpoint(BaseEndpoint):
    """Measure complete audio responses; no first-audio timestamp is inferred."""

    def format_payload(self, request_info: RequestInfo) -> dict[str, Any]:
        """Format one text input with explicit voice and optional server parameters."""
        if not request_info.turns:
            raise ValueError("Speech endpoint requires at least one turn")
        turn = request_info.turns[-1]
        if len(turn.texts) != 1 or len(turn.texts[0].contents) != 1:
            raise ValueError("Speech endpoint requires exactly one text input")
        payload = {
            "model": turn.model or request_info.model_endpoint.primary_model_name,
            "input": turn.texts[0].contents[0],
            "response_format": "wav",
        }
        payload.update(request_info.model_endpoint.endpoint.extra)
        payload.update(turn.extra_body or {})
        if not isinstance(payload.get("input"), str) or not payload["input"].strip():
            raise ValueError("Speech endpoint requires nonempty input text")
        if not payload.get("voice"):
            raise ValueError(
                "Speech endpoint requires voice via --extra-inputs or dataset extra"
            )
        validate_speech_output_options(
            payload, pcm_output=self.model_endpoint.endpoint.pcm_output
        )
        return payload

    def parse_response(
        self, response: InferenceServerResponse
    ) -> ParsedResponse | None:
        """Accept only complete, nonempty PCM sample frames or finite-length PCM WAV."""
        if not isinstance(response, BinaryResponse):
            return None
        content_type = (response.content_type or "").split(";", 1)[0].strip().lower()
        body = response.raw_bytes
        if not body:
            return None
        is_wav = body[:4] == b"RIFF" and body[8:12] == b"WAVE"
        if content_type in _WAV_TYPES or (
            content_type == "application/octet-stream" and is_wav
        ):
            audio = self._parse_wav(body)
        elif content_type in {"audio/pcm", "application/octet-stream"}:
            pcm = self.model_endpoint.endpoint.pcm_output
            if pcm is None or len(body) % (2 * pcm.channels):
                return None
            audio = AudioResponseData(
                frames=len(body) // (2 * pcm.channels),
                sample_rate=pcm.sample_rate,
                channels=pcm.channels,
            )
        else:
            return None
        return ParsedResponse(perf_ns=response.perf_ns, data=audio) if audio else None

    @staticmethod
    def _parse_wav(body: bytes) -> AudioResponseData | None:
        """Check the declared container and sample counts before trusting duration."""
        if len(body) < 12 or int.from_bytes(body[4:8], "little") + 8 != len(body):
            return None
        chunks = SpeechEndpoint._wav_chunk_fields(body)
        if chunks is None:
            return None
        data_bytes, block_align = chunks
        try:
            with wave.open(io.BytesIO(body), "rb") as wav:
                frames = wav.getnframes()
                channels = wav.getnchannels()
                sample_rate = wav.getframerate()
                frame_bytes = channels * wav.getsampwidth()
                if (
                    frames <= 0
                    or sample_rate <= 0
                    or block_align != frame_bytes
                    or data_bytes % frame_bytes
                    or len(wav.readframes(frames + 1)) != frames * frame_bytes
                ):
                    return None
                return AudioResponseData(
                    frames=frames, sample_rate=sample_rate, channels=channels
                )
        except (wave.Error, EOFError, RuntimeError):
            return None

    @staticmethod
    def _wav_chunk_fields(body: bytes) -> tuple[int, int] | None:
        """Return the declared data length and block align, or None if incomplete.

        ``wave`` rounds the declared length down to whole frames, reads what is
        available and ignores everything after the data chunk, so a truncated
        response could otherwise pass as a shorter complete file. It also
        ignores the block align field.
        """
        offset = 12
        data_bytes = None
        block_align = None
        while offset < len(body):
            if offset + 8 > len(body):
                return None
            size = int.from_bytes(body[offset + 4 : offset + 8], "little")
            if data_bytes is None and body[offset : offset + 4] == b"data":
                data_bytes = size
            elif block_align is None and body[offset : offset + 4] == b"fmt ":
                block_align = int.from_bytes(body[offset + 20 : offset + 22], "little")
            offset += 8 + size + (size & 1)
        if offset != len(body) or data_bytes is None or block_align is None:
            return None
        return data_bytes, block_align
