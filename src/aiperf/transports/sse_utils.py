# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import time
from collections.abc import AsyncIterator

import orjson

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.exceptions import SSEResponseError
from aiperf.common.models import SSEField, SSEMessage

_logger = AIPerfLogger(__name__)
_SSE_COMMENT_FIELD_NAME = "comment"
_SSE_DATA_FIELD_NAME = "data"
_SSE_DATA_SPACE_PREFIX_BYTES = b"data: "
_SSE_ASCII_PADDING_BYTES = b" \t"
_SSE_ERROR_EVENT_VALUE = "error"
_SSE_EVENT_FIELD_NAME = "event"
# Bytes-level, so non-ASCII separators and \x0b-\x0c survive into the parser.
_SSE_MESSAGE_PADDING = b" \t\r\n"


def _find_next_delimiter(
    buffer: bytearray, scan_from: int, prefer_crlf: bool
) -> tuple[int, int, bool]:
    """Find the earliest SSE event delimiter, prioritizing the stream's active style.

    Only ``\\n\\n`` and ``\\r\\n\\r\\n`` are checked; the SSE spec also allows
    ``\\r\\r`` and mixed combos like ``\\n\\r\\n``, which real LLM servers do not
    emit. Checking the active style first avoids O(N^2) failed full-tail scans
    on coalesced CRLF streams. When found at ``idx``, pre-filtering the bounded
    prefix ``[scan_from, idx)`` with a 1-byte SIMD ``memchr`` scan for the
    alternate delimiter's byte (``\\r`` or ``\\n``) keeps cost bounded by the
    event's length while preserving exact boundaries in mixed-delimiter streams
    (e.g. CRLF proxy keep-alive pings interleaved with LF events).
    """
    if prefer_crlf:
        idx = buffer.find(b"\r\n\r\n", scan_from)
        if idx != -1:
            nl_idx = buffer.find(b"\n", scan_from, idx)
            if nl_idx != -1:
                lf_idx = buffer.find(b"\n\n", nl_idx, idx)
                if lf_idx != -1:
                    return lf_idx, 2, False
            return idx, 4, True
        idx = buffer.find(b"\n\n", scan_from)
        if idx != -1:
            return idx, 2, False
        return -1, 0, True

    idx = buffer.find(b"\n\n", scan_from)
    if idx != -1:
        cr_idx = buffer.find(b"\r", scan_from, idx)
        if cr_idx != -1:
            # end=idx+1 handles overlapping \r\n\r\n\n where byte idx is shared.
            crlf_idx = buffer.find(b"\r\n\r\n", cr_idx, idx + 1)
            if crlf_idx != -1:
                return crlf_idx, 4, True
        return idx, 2, False
    idx = buffer.find(b"\r\n\r\n", scan_from)
    if idx != -1:
        return idx, 4, True
    return -1, 0, False


def _try_parse_canonical_data_message(
    buffer: bytearray,
    msg_start: int,
    msg_end: int,
    perf_ns: int,
    *,
    known_no_cr: bool = False,
) -> SSEMessage | None:
    """Fast-path canonical single-line ``data: <payload>`` frames, avoiding strip/parse overhead."""
    payload_start = msg_start + 6
    if (
        msg_end <= payload_start
        or not buffer.startswith(_SSE_DATA_SPACE_PREFIX_BYTES, msg_start)
        or buffer[payload_start] in _SSE_ASCII_PADDING_BYTES
        or buffer[msg_end - 1] in _SSE_MESSAGE_PADDING
        or buffer.find(b"\n", payload_start, msg_end) != -1
        or (not known_no_cr and buffer.find(b"\r", payload_start, msg_end) != -1)
    ):
        return None
    value = buffer[payload_start:msg_end].decode("utf-8", errors="replace")
    return SSEMessage(
        perf_ns=perf_ns,
        packets=[SSEField(name=_SSE_DATA_FIELD_NAME, value=value)],
    )


def _raise_for_data_error(data_content: str) -> None:
    """Raise when a candidate SSE data payload contains a structured error."""
    try:
        payload = orjson.loads(data_content)
    except orjson.JSONDecodeError:
        return

    if not isinstance(payload, dict):
        return

    error = payload.get("error")
    if not error:
        return

    error_code = 502
    if isinstance(error, dict):
        error_message = error.get("message")
        code = error.get("code")
        if isinstance(code, int) and not isinstance(code, bool) and 400 <= code <= 599:
            error_code = code
        if not isinstance(error_message, str):
            error_message = orjson.dumps(error).decode()
    elif isinstance(error, str):
        error_message = error
    else:
        error_message = orjson.dumps(error).decode()

    raise SSEResponseError(
        f"Error occurred in SSE response: {error_message}", error_code=error_code
    )


def _classify_message_fields(message: SSEMessage) -> tuple[bool, bool]:
    """Return named-error and structured-data-candidate flags."""
    has_error_event = False
    has_data_error_candidate = False
    for packet in message.packets:
        if packet.name == _SSE_DATA_FIELD_NAME:
            if packet.value is not None and '"error"' in packet.value:
                has_data_error_candidate = True
            continue
        if (
            packet.name.casefold() == _SSE_EVENT_FIELD_NAME
            and packet.value is not None
            and packet.value.casefold() == _SSE_ERROR_EVENT_VALUE
        ):
            has_error_event = True
    return has_error_event, has_data_error_candidate


class AsyncSSEStreamReader:
    """Parse Server-Sent Events (SSE) stream with per-message timestamps.

    Parsing logic based on the official HTML SSE Living Standard:
    https://html.spec.whatwg.org/multipage/server-sent-events.html#parsing-an-event-stream

    This class can be used to read an SSE stream incrementally, parsing individual messages
    as they arrive from the server. Each message will receive its own timestamp for
    accurate Time-To-First-Token (TTFT) and Inter-Chunk-Latency (ICL) measurements.

    SSE Format:
        Server-Sent Events are text-based, with messages delimited by double newlines.
        Supports both \n\n and \r\n\r\n delimiters:

        data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1749678185,"model":"gpt2","choices":[{"index":0,"delta":{"content":"Hello","tool_calls":[]}}]}

        data: {"id":"chatcmpl-2","object":"chat.completion.chunk","created":1749678185,"model":"gpt2","choices":[{"index":0,"delta":{"content":" World","tool_calls":[]},"finish_reason":"length"}]}

        data: [DONE]

    Parsing Strategy:
        1. Read response in chunks
        2. Accumulate chunks in buffer until delimiter found (\n\n or \r\n\r\n)
        3. Parse complete message (fast-pathing canonical single-line ``data: ``
           frames, falling back to SSEMessage.parse() for all other shapes)
        4. Timestamp message at arrival time
        5. Repeat until stream ends

    Args:
        async_iter: Async iterator that yields bytes objects of the raw SSE message.

    Returns:
        Async iterator of SSEMessage objects, each containing:
            - perf_ns: Timestamp when message arrived (nanoseconds)
            - packets: List of SSEField objects, each containing:
                - name: Name of the field (e.g. "data", "event", "id", "retry", "comment")
                - value: Value of the field

    Memory Efficiency:
        The buffer is trimmed after each message is parsed, keeping memory usage
        bounded even for very long SSE streams. Peak memory is approximately:
            buffer_size + chunk_size ≈ typical_message_size + async_iter chunk size

    Error Handling:
        - Unicode decode errors use 'replace' strategy (invalid bytes -> �)
        - Malformed messages are parsed as-is (SSEMessage.parse is permissive, so it will not raise an exception)
        - Empty messages are skipped

    Performance:
        - Incremental parsing minimizes latency (messages available as they arrive)
        - Chunk-based reading is memory efficient
        - Per-message timestamps enable accurate token-level timing
    """

    def __init__(self, async_iter: AsyncIterator[bytes]):
        self._async_iter = async_iter

    async def read_complete_stream(self) -> list[SSEMessage]:
        """Read the complete SSE stream and return a list of SSE messages."""
        messages: list[SSEMessage] = []
        async for message in self:
            AsyncSSEStreamReader.inspect_message_for_error(message)
            messages.append(message)
        return messages

    @staticmethod
    def inspect_message_for_error(message: SSEMessage) -> None:
        """Raise for named SSE errors or structured ``data`` error payloads.

        A named error uses its first comment when present. Without a comment,
        structured data supplies the message and code before the unknown-error
        fallback. Data is checked for the exact marker before JSON decoding to
        keep normal streaming messages on the fast path.
        """
        if (
            len(message.packets) == 1
            and message.packets[0].name == _SSE_DATA_FIELD_NAME
        ):
            data_content = message.packets[0].value
            if data_content is not None and '"error"' in data_content:
                _raise_for_data_error(data_content)
            return

        has_error_event, has_data_error_candidate = _classify_message_fields(message)

        if has_error_event:
            error_message = None
            for packet in message.packets:
                if packet.name == _SSE_COMMENT_FIELD_NAME:
                    error_message = packet.value
                    break

            if error_message is not None:
                raise SSEResponseError(
                    f"Error occurred in SSE response: {error_message}",
                    error_code=502,
                )

        if has_data_error_candidate:
            _raise_for_data_error(message.extract_data_content())

        if has_error_event:
            raise SSEResponseError(
                f"Error occurred in SSE response: Unknown error in SSE response: {message}",
                error_code=502,
            )

    async def __aiter__(self) -> AsyncIterator[SSEMessage]:
        """Iterate over the SSE stream in a performant manner and yield parsed SSE messages as they arrive."""

        # Use bytearray for efficient buffer operations (mutable, no copy overhead).
        # We track a `consumed` offset instead of deleting from the front on every
        # message, which avoids an O(remaining) memmove per message. The buffer is
        # compacted once per chunk instead.
        buffer = bytearray()
        consumed = 0
        # Where to start the next delimiter search (avoids re-scanning checked bytes).
        search_offset = 0
        prefer_crlf = False
        _perf_counter_ns = time.perf_counter_ns
        _find = buffer.find
        _trace_enabled = _logger.is_trace_enabled

        # Stream response body incrementally from the async iterator
        async for chunk in self._async_iter:
            # Capture timestamp immediately when chunk arrives
            # This will provide us with the most accurate TTFT and ICL measurements
            chunk_perf_ns = _perf_counter_ns()

            buffer += chunk
            buf_len = len(buffer)

            # Parse complete messages from buffer.
            while consumed < buf_len:
                # A delimiter can span two chunks: all but its last byte may
                # already be in the buffer from the previous chunk. We must back
                # up by the length of the longest delimiter (\r\n\r\n) minus 1,
                # i.e. 3 bytes, to re-scan that overlap region.
                scan_from = search_offset - 3
                if scan_from < consumed:
                    scan_from = consumed

                known_no_cr = False
                if prefer_crlf:
                    delimiter_index, delimiter_length, prefer_crlf = (
                        _find_next_delimiter(buffer, scan_from, True)
                    )
                    if delimiter_index == -1:
                        search_offset = buf_len
                        break
                else:
                    delimiter_index = _find(b"\n\n", scan_from)
                    if delimiter_index == -1:
                        delimiter_index = _find(b"\r\n\r\n", scan_from)
                        if delimiter_index == -1:
                            search_offset = buf_len
                            break
                        delimiter_length = 4
                        prefer_crlf = True
                    else:
                        cr_idx = _find(b"\r", scan_from, delimiter_index)
                        crlf_idx = (
                            -1
                            if cr_idx == -1
                            else _find(b"\r\n\r\n", cr_idx, delimiter_index + 1)
                        )
                        if crlf_idx != -1:
                            delimiter_index = crlf_idx
                            delimiter_length = 4
                            prefer_crlf = True
                        else:
                            delimiter_length = 2
                            known_no_cr = cr_idx == -1 and scan_from == consumed

                msg_start = consumed
                consumed = delimiter_index + delimiter_length
                search_offset = consumed

                fast_msg = _try_parse_canonical_data_message(
                    buffer,
                    msg_start,
                    delimiter_index,
                    chunk_perf_ns,
                    known_no_cr=known_no_cr,
                )
                if fast_msg is not None:
                    trace_val = fast_msg.packets[0].value if _trace_enabled else None
                    yield fast_msg
                    if _trace_enabled:
                        _logger.trace(f"Parsed SSE message: data: {trace_val}...")
                    continue

                raw_message = (
                    buffer[msg_start:delimiter_index]
                    .strip(_SSE_MESSAGE_PADDING)
                    .decode("utf-8", errors="replace")
                )

                if not raw_message:
                    if _trace_enabled:
                        _logger.trace(
                            f"Skipping empty SSE message at chunk {chunk_perf_ns}"
                        )
                    continue

                yield SSEMessage.parse(raw_message, chunk_perf_ns)

                if _trace_enabled:
                    _logger.trace(f"Parsed SSE message: {raw_message}...")

            # Compact: discard consumed bytes once per chunk instead of per message
            if consumed > 0:
                del buffer[:consumed]
                search_offset -= consumed
                consumed = 0

        # Handle any remaining data in buffer after stream ends
        # Some servers don't send final delimiter
        remaining = buffer[consumed:].strip(_SSE_MESSAGE_PADDING)
        if remaining:
            final_perf_ns = time.perf_counter_ns()
            raw_message = remaining.decode("utf-8", errors="replace")
            yield SSEMessage.parse(raw_message, final_perf_ns)

            if _logger.is_trace_enabled:
                _logger.trace(f"Parsed final SSE message: {raw_message}...")
