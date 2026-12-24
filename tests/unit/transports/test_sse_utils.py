# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import time
from collections.abc import AsyncIterator

import orjson
import pytest
from pytest import param

from aiperf.common.exceptions import SSEResponseError
from aiperf.common.models import SSEField, SSEMessage
from aiperf.transports import sse_utils
from aiperf.transports.sse_utils import AsyncSSEStreamReader, _find_next_delimiter


@pytest.fixture
def base_perf_ns() -> int:
    """Fixture providing a base performance counter timestamp."""
    return 1234567890123456789


@pytest.fixture
def expected_empty_message(base_perf_ns: int) -> SSEMessage:
    """Fixture providing an empty SSE message structure."""
    return SSEMessage(perf_ns=base_perf_ns, packets=[])


class TestParseSSEMessage:
    """Comprehensive test suite for SSE message parsing functionality."""

    @pytest.mark.parametrize(
        "raw_message",
        [
            "",  # Completely empty
            "\n",  # Single newline
            "\n\n",  # Multiple newlines
            "   ",  # Only whitespace
            "   \n   \n   ",  # Mixed whitespace and newlines
        ],
    )
    def test_parse_empty_messages(
        self, raw_message: str, base_perf_ns: int, expected_empty_message: SSEMessage
    ) -> None:
        """Test parsing of empty or whitespace-only messages."""
        result = SSEMessage.parse(raw_message, base_perf_ns)
        assert result.perf_ns == expected_empty_message.perf_ns
        assert result.packets == expected_empty_message.packets

    @pytest.mark.parametrize(
        "field_name,field_value,expected_name,expected_value",
        [
            # Standard SSE field types
            param("data", "Hello World", "data", "Hello World", id="data"),
            param("event", "message", "event", "message", id="event"),
            param("id", "123456", "id", "123456", id="id"),
            param("retry", "5000", "retry", "5000", id="retry"),
            # Custom field names
            param(
                "custom-field",
                "custom-value",
                "custom-field",
                "custom-value",
                id="custom",
            ),
            param(
                "X-Custom-Header",
                "header-value",
                "X-Custom-Header",
                "header-value",
                id="custom-case-preserved",
            ),
            # Case sensitivity tests (should preserve original case)
            param("Data", "test", "Data", "test", id="data-case-preserved"),
            param("EVENT", "test", "EVENT", "test", id="event-case-preserved"),
            # Empty values
            param("data", "", "data", "", id="empty-data"),
            param("event", "", "event", "", id="empty-event"),
        ],
    )  # fmt: skip
    def test_parse_single_field_messages(
        self,
        field_name: str,
        field_value: str,
        expected_name: str,
        expected_value: str,
        base_perf_ns: int,
    ) -> None:
        """Test parsing of messages with single field."""
        raw_message = f"{field_name}: {field_value}"
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert result.perf_ns == base_perf_ns
        assert len(result.packets) == 1
        assert result.packets[0].name == expected_name
        assert type(result.packets[0].name) is str
        assert result.packets[0].value == expected_value

    @pytest.mark.parametrize(
        "field_name",
        [
            "data",
            "event",
            "id",
            "retry",
            "custom-field",
        ],
    )
    def test_parse_field_without_colon(
        self, field_name: str, base_perf_ns: int
    ) -> None:
        """Test parsing of fields without colon (no value)."""
        raw_message = field_name
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert result.perf_ns == base_perf_ns
        assert len(result.packets) == 1
        assert result.packets[0].name == field_name
        assert result.packets[0].value is None

    @pytest.mark.parametrize(
        "comment_text",
        [
            "This is a comment",
            "Another comment with special chars: !@#$%^&*()",
            "",  # Empty comment
            "Multi word comment with spaces",
        ],
    )
    def test_parse_comment_messages(self, comment_text: str, base_perf_ns: int) -> None:
        """Test parsing of comment messages (empty field name)."""
        raw_message = f": {comment_text}"
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert result.perf_ns == base_perf_ns
        assert len(result.packets) == 1
        assert result.packets[0].name == "comment"
        assert type(result.packets[0].name) is str
        assert result.packets[0].value == comment_text

    def test_parse_multiline_complex_message(self, base_perf_ns: int) -> None:
        """Test parsing of complex multi-line SSE message."""
        raw_message = """data: {"message": "Hello"}
event: user-message
id: msg-123
retry: 3000
data: {"continuation": "World"}
: This is a comment
custom-header: custom-value
field-without-value"""

        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert result.perf_ns == base_perf_ns
        assert len(result.packets) == 8

        # Verify each field
        expected_fields = [
            SSEField(name="data", value='{"message": "Hello"}'),
            SSEField(name="event", value="user-message"),
            SSEField(name="id", value="msg-123"),
            SSEField(name="retry", value="3000"),
            SSEField(name="data", value='{"continuation": "World"}'),
            SSEField(name="comment", value="This is a comment"),
            SSEField(name="custom-header", value="custom-value"),
            SSEField(name="field-without-value", value=None),
        ]

        for i, expected_field in enumerate(expected_fields):
            assert result.packets[i].name == expected_field.name
            assert result.packets[i].value == expected_field.value

    @pytest.mark.parametrize(
        "raw_message,expected_packet_count",
        [
            # Multiple data fields
            ("data: line1\ndata: line2\ndata: line3", 3),
            # Mixed fields with empty lines
            ("data: test\n\nevent: msg\n\nid: 123", 3),
            # Comments interspersed
            (": comment1\ndata: test\n: comment2", 3),
            # Fields without values
            ("field1\nfield2\nfield3", 3),
        ],
    )
    def test_parse_multiple_fields(
        self, raw_message: str, expected_packet_count: int, base_perf_ns: int
    ) -> None:
        """Test parsing of messages with multiple fields."""
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert result.perf_ns == base_perf_ns
        assert len(result.packets) == expected_packet_count

    @pytest.mark.parametrize(
        "raw_message,field_name,field_value",
        [
            # Leading/trailing whitespace in field names and values
            ("  data  :  test value  ", "data", "test value"),
            ("\tdata\t:\ttest\t", "data", "test"),
            ("data:value", "data", "value"),  # No spaces around colon
            # Whitespace in field without colon
            ("  field-name  ", "field-name", None),
            # Whitespace in comments
            ("  :  comment text  ", "comment", "comment text"),
        ],
    )
    def test_parse_whitespace_handling(
        self,
        raw_message: str,
        field_name: str,
        field_value: str | None,
        base_perf_ns: int,
    ) -> None:
        """Test proper handling of whitespace in field parsing."""
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert result.perf_ns == base_perf_ns
        assert len(result.packets) == 1
        assert result.packets[0].name == field_name
        assert result.packets[0].value == field_value

    @pytest.mark.parametrize(
        "colon_content",
        [
            "data: value: with: multiple: colons",
            "data: key:value pairs",
            "data: http://example.com:8000/path",
            "data: time:12:34:56",
        ],
    )
    def test_parse_multiple_colons_in_value(
        self, colon_content: str, base_perf_ns: int
    ) -> None:
        """Test parsing when field values contain multiple colons."""
        result = SSEMessage.parse(colon_content, base_perf_ns)

        assert result.perf_ns == base_perf_ns
        assert len(result.packets) == 1
        assert result.packets[0].name == "data"

        # Value should be everything after the first colon
        expected_value = colon_content.split(":", 1)[1].strip()
        assert result.packets[0].value == expected_value

    def test_parse_json_data_field(self, base_perf_ns: int) -> None:
        """Test parsing of JSON data in SSE fields."""
        json_data = (
            '{"type": "message", "content": "Hello, World!", "timestamp": 1234567890}'
        )
        raw_message = f"data: {json_data}"

        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert result.perf_ns == base_perf_ns
        assert len(result.packets) == 1
        assert result.packets[0].name == "data"
        assert result.packets[0].value == json_data

    def test_parse_real_world_sse_example(self, base_perf_ns: int) -> None:
        """Test parsing of a real-world SSE message example."""
        raw_message = """event: message
data: {"id": "chatcmpl-123", "object": "chat.completion.chunk"}
data: {"choices": [{"delta": {"content": "Hello"}, "index": 0}]}
id: msg_123
retry: 5000"""

        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert result.perf_ns == base_perf_ns
        assert len(result.packets) == 5

        # Verify structure
        assert result.packets[0].name == "event"
        assert result.packets[0].value == "message"

        assert result.packets[1].name == "data"
        assert '"id": "chatcmpl-123"' in result.packets[1].value  # type: ignore

        assert result.packets[2].name == "data"
        assert '"content": "Hello"' in result.packets[2].value  # type: ignore

        assert result.packets[3].name == "id"
        assert result.packets[3].value == "msg_123"

        assert result.packets[4].name == "retry"
        assert result.packets[4].value == "5000"

    @pytest.mark.parametrize(
        "special_chars",
        [
            "unicode: 你好世界",
            "emoji: 🚀💻🎉",
            "special: !@#$%^&*()_+-=[]{}|;':\",./<>?",
            "newlines_in_value: line1\\nline2\\nline3",
            "tabs_and_spaces: \t  value  \t",
        ],
    )
    def test_parse_special_characters(
        self, special_chars: str, base_perf_ns: int
    ) -> None:
        """Test parsing of fields containing special characters."""
        raw_message = f"data: {special_chars}"
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert result.perf_ns == base_perf_ns
        assert len(result.packets) == 1
        assert result.packets[0].name == "data"
        assert result.packets[0].value == special_chars.strip()

    def test_sse_message_inheritance(self, base_perf_ns: int) -> None:
        """Test that SSEMessage properly implements InferenceServerResponse Protocol."""
        result = SSEMessage.parse("data: test", base_perf_ns)

        # Should have the perf_ns field required by InferenceServerResponse Protocol
        assert hasattr(result, "perf_ns")
        assert result.perf_ns == base_perf_ns

        # Should have the packets field specific to SSEMessage
        assert hasattr(result, "packets")
        assert isinstance(result.packets, list)

    def test_sse_field_dataclass(self, base_perf_ns: int) -> None:
        """Test that SSEField dataclass works correctly."""
        result = SSEMessage.parse("data: test_value", base_perf_ns)

        field = result.packets[0]
        assert isinstance(field, SSEField)
        assert field.name == "data"
        assert type(field.name) is str
        assert field.value == "test_value"

    @pytest.mark.parametrize(
        "perf_ns_value",
        [
            0,
            1,
            1234567890123456789,
            9223372036854775807,  # max int64
        ],
    )
    def test_perf_ns_values(self, perf_ns_value: int) -> None:
        """Test various perf_ns timestamp values."""
        result = SSEMessage.parse("data: test", perf_ns_value)
        assert result.perf_ns == perf_ns_value

    def test_parse_with_fixture_data(
        self, complex_sse_message_data: dict[str, str], base_perf_ns: int
    ) -> None:
        """Test parsing using complex fixture data."""
        for _, raw_message in complex_sse_message_data.items():
            result = SSEMessage.parse(raw_message, base_perf_ns)

            assert result.perf_ns == base_perf_ns
            assert len(result.packets) > 0

            # Verify all packets are properly formed
            for packet in result.packets:
                assert isinstance(packet, SSEField)
                assert packet.name is not None
                # value can be None for fields without values

    def test_parse_edge_cases(
        self, edge_case_inputs: dict[str, str], base_perf_ns: int
    ) -> None:
        """Test parsing with edge case inputs."""
        for case_name, raw_message in edge_case_inputs.items():
            result = SSEMessage.parse(raw_message, base_perf_ns)

            assert result.perf_ns == base_perf_ns
            assert isinstance(result.packets, list)

            # Some edge cases should produce empty packets lists
            if case_name in [
                "empty_string",
                "only_newlines",
                "only_whitespace",
                "mixed_whitespace",
            ]:
                assert len(result.packets) == 0
            else:
                assert len(result.packets) > 0

    @pytest.mark.parametrize("line_ending", ["\n", "\r\n", "\r"])
    def test_parse_different_line_endings(
        self, line_ending: str, base_perf_ns: int
    ) -> None:
        """Test parsing with different line ending styles."""
        # Note: The current implementation splits on "\n" only
        # This test documents the current behavior
        lines = ["data: line1", "data: line2", "data: line3"]
        raw_message = line_ending.join(lines)

        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert result.perf_ns == base_perf_ns

        if line_ending == "\n":
            # Standard newlines should work
            assert len(result.packets) == 3
        else:
            # Other line endings might not be split properly
            # This documents current behavior - could be enhanced in future
            assert len(result.packets) >= 1

    def test_parse_sse_message_immutability(self, base_perf_ns: int) -> None:
        """Test that parsing produces immutable-like results."""
        raw_message = "data: test"
        result1 = SSEMessage.parse(raw_message, base_perf_ns)
        result2 = SSEMessage.parse(raw_message, base_perf_ns)

        # Should produce equivalent but separate objects
        assert result1.perf_ns == result2.perf_ns
        assert len(result1.packets) == len(result2.packets)
        assert result1.packets[0].name == result2.packets[0].name
        assert result1.packets[0].value == result2.packets[0].value

        # But should be separate objects
        assert result1 is not result2
        assert result1.packets is not result2.packets

    @pytest.mark.parametrize(
        "field_str",
        [
            param("data", id="data"),
            param("event", id="event"),
            param("id", id="id"),
            param("retry", id="retry"),
        ],
    )  # fmt: skip
    def test_standard_fields_use_plain_strings(
        self, field_str: str, base_perf_ns: int
    ) -> None:
        """Test that standard SSE field names are stored as exact strings."""
        raw_message = f"{field_str}: test"
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert result.packets[0].name == field_str
        assert type(result.packets[0].name) is str

    def test_comment_field_special_handling(self, base_perf_ns: int) -> None:
        """Test special handling of comment fields (empty field name)."""
        raw_message = ": this is a comment"
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert len(result.packets) == 1
        assert result.packets[0].name == "comment"
        assert type(result.packets[0].name) is str
        assert result.packets[0].value == "this is a comment"

    @pytest.mark.parametrize(
        "field_name_case", ["data", "DATA", "Data", "dAtA", "Event", "ID", "RETRY"]
    )
    def test_case_sensitivity_preservation(
        self, field_name_case: str, base_perf_ns: int
    ) -> None:
        """Test that field name case is preserved exactly as provided."""
        raw_message = f"{field_name_case}: test"
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert len(result.packets) == 1
        assert result.packets[0].name == field_name_case
        assert type(result.packets[0].name) is str

    def test_differently_cased_data_field_is_not_extracted(
        self, base_perf_ns: int
    ) -> None:
        """Differently-cased names remain custom fields under the SSE protocol."""
        result = SSEMessage.parse('Data: {"key": "value"}', base_perf_ns)

        assert result.packets[0].name == "Data"
        assert result.get_text() is None
        assert result.get_json() is None


class TestParseSSEMessageUnicode:
    """Unicode separators in data are not SSE field delimiters."""

    @pytest.mark.parametrize(
        "separator,line_ending",
        [
            param("\u0085", "\n", id="next-line-lf"),
            param("\u2028", "\n", id="line-separator-lf"),
            param("\u2029", "\n", id="paragraph-separator-lf"),
            param("\u2028", "\r\n", id="line-separator-crlf"),
            param("\u2028", "\r", id="line-separator-cr"),
        ],
    )  # fmt: skip
    def test_parse_named_event_preserves_unicode_json_content(
        self, separator: str, line_ending: str, base_perf_ns: int
    ) -> None:
        payload = {"delta": {"type": "text_delta", "text": f"before{separator}after"}}
        data = orjson.dumps(payload).decode()
        raw_message = f"event: content_block_delta{line_ending}data: {data}"
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert result.get_json() == payload
        assert result.extract_data_content() == data
        assert [packet.name for packet in result.packets] == ["event", "data"]

    def test_parse_named_event_preserves_unicode_bytes(self, base_perf_ns: int) -> None:
        payload = {"delta": {"type": "text_delta", "text": "a\u0085b\u2028c\u2029d"}}
        data = orjson.dumps(payload)
        result = SSEMessage.parse(
            b"event: content_block_delta\ndata: " + data, base_perf_ns
        )

        assert result.get_json() == payload
        assert [packet.name for packet in result.packets] == ["event", "data"]

    def test_parse_named_event_preserves_unicode_plain_text(
        self, base_perf_ns: int
    ) -> None:
        text = "before\u2028after"
        result = SSEMessage.parse(f"event: message\ndata: {text}", base_perf_ns)

        assert result.get_text() == text
        assert [packet.name for packet in result.packets] == ["event", "data"]


class TestParseSSEMessageEdgeWhitespace:
    """Only ASCII space and tab are stripped from field edges."""

    @pytest.mark.parametrize(
        "prefix,value",
        [
            param("", "\u2028", id="fast-path-line-separator-only"),
            param("", "tok\u2029", id="fast-path-trailing-paragraph-separator"),
            param("", "\x1ftok", id="fast-path-leading-unit-separator"),
            param("event: message\n", "\u0085tok", id="named-event-leading-next-line"),
            param("event: message\n", "tok\x0c", id="named-event-trailing-form-feed"),
        ],
    )  # fmt: skip
    def test_parse_preserves_non_padding_edges(
        self, prefix: str, value: str, base_perf_ns: int
    ) -> None:
        result = SSEMessage.parse(f"{prefix}data: {value}", base_perf_ns)

        assert result.get_text() == value

    @pytest.mark.parametrize(
        "prefix",
        [
            param("", id="fast-path"),
            param("event: message\n", id="named-event"),
        ],
    )  # fmt: skip
    def test_parse_strips_ascii_padding_around_done(
        self, prefix: str, base_perf_ns: int
    ) -> None:
        result = SSEMessage.parse(f"{prefix}data: \t [DONE] \t", base_perf_ns)

        assert result.extract_data_content() == "[DONE]"
        assert result.get_json() is None

    def test_parse_continuation_line_preserves_leading_separator(
        self, base_perf_ns: int
    ) -> None:
        result = SSEMessage.parse('event: x\ndata: {"a":"b\n\u2028c"}', base_perf_ns)

        assert result.extract_data_content() == '{"a":"b\\n\u2028c"}'
        assert result.get_json() == {"a": "b\n\u2028c"}


class TestParseSSEMessageIncompleteJSON:
    """Tests for SSE messages where a literal newline in a JSON value splits a data field."""

    def test_embedded_newline_in_json_content(self, base_perf_ns: int) -> None:
        """A literal newline inside a JSON string value is re-joined and escaped."""
        raw_message = (
            'data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":"'
            "\n"
            '","function_call":null,"role":"assistant"}}]}'
        )
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert len(result.packets) == 1
        assert result.packets[0].name == "data"

        import orjson

        parsed = orjson.loads(result.packets[0].value)
        assert parsed["choices"][0]["delta"]["content"] == "\n"
        assert parsed["choices"][0]["delta"]["function_call"] is None

    def test_multiple_embedded_newlines(self, base_perf_ns: int) -> None:
        """Multiple literal newlines are all re-joined and escaped."""
        raw_message = 'data: {"content":"line1\nline2\nline3"}'
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert len(result.packets) == 1
        assert result.packets[0].name == "data"

        import orjson

        parsed = orjson.loads(result.packets[0].value)
        assert parsed["content"] == "line1\nline2\nline3"

    def test_complete_json_not_affected(self, base_perf_ns: int) -> None:
        """Complete JSON objects are never treated as needing continuation."""
        raw_message = 'data: {"id":"1","choices":[{"delta":{"content":"hello"}}]}'
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert len(result.packets) == 1
        assert result.packets[0].name == "data"

        import orjson

        parsed = orjson.loads(result.packets[0].value)
        assert parsed["choices"][0]["delta"]["content"] == "hello"

    def test_non_json_data_not_affected(self, base_perf_ns: int) -> None:
        """Data fields that don't start with '{' are never treated as incomplete JSON."""
        raw_message = "data: plain text\ncustom-header: value"
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert len(result.packets) == 2
        assert result.packets[0].name == "data"
        assert result.packets[0].value == "plain text"
        assert result.packets[1].name == "custom-header"

    def test_complete_json_followed_by_other_fields(self, base_perf_ns: int) -> None:
        """Other SSE fields after a complete JSON data field parse normally."""
        raw_message = 'data: {"content":"hello"}\nevent: message\nid: 123'
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert len(result.packets) == 3
        assert result.packets[0].name == "data"
        assert result.packets[1].name == "event"
        assert result.packets[1].value == "message"
        assert result.packets[2].name == "id"
        assert result.packets[2].value == "123"

    def test_incomplete_json_followed_by_data_line(self, base_perf_ns: int) -> None:
        """A new data: line after incomplete JSON is treated as a new field, not continuation."""
        raw_message = 'data: {"incomplete": true\ndata: {"second": "message"}'
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert len(result.packets) == 2
        assert result.packets[0].name == "data"
        assert result.packets[1].name == "data"

    def test_real_world_bug_report_re_joined(self, base_perf_ns: int) -> None:
        """Reproduce the exact scenario from the bug report.

        The server emitted a raw 0x0A byte in the JSON content field, which split
        the SSE data line. After re-joining and escaping, the value is valid JSON.
        Without the fix, this produces 2 packets with truncated/garbage field names.
        """
        raw_message = (
            'data: {"id":"chatcmpl-1e910357-2256-4808-a201-44ee43860885",'
            '"choices":[{"index":0,"delta":{"content":"'
            "\n"
            '","function_call":null,"tool_calls":null,"role":"assistant",'
            '"refusal":null,"reasoning_content":null}}],'
            '"created":1771899390,"model":"openai/gpt-oss-20b",'
            '"object":"chat.completion.chunk","usage":null}'
        )
        result = SSEMessage.parse(raw_message, base_perf_ns)

        assert len(result.packets) == 1
        assert result.packets[0].name == "data"

        parsed = orjson.loads(result.packets[0].value)
        assert parsed["id"] == "chatcmpl-1e910357-2256-4808-a201-44ee43860885"
        assert parsed["choices"][0]["delta"]["content"] == "\n"
        assert parsed["choices"][0]["delta"]["function_call"] is None


class TestParseSSEMessagePerformance:
    @pytest.mark.performance
    def test_parse_large_message(self, base_perf_ns: int) -> None:
        """Test parsing performance with large messages."""
        # Create a large SSE message with many fields
        large_data = "x" * 10000  # 10KB of data
        raw_message = f"data: {large_data}"

        start_time = time.perf_counter()
        result = SSEMessage.parse(raw_message, base_perf_ns)
        end_time = time.perf_counter()

        # Should parse quickly (less than 200ms for 10KB)
        assert (end_time - start_time) < 0.2
        assert result.perf_ns == base_perf_ns
        assert len(result.packets) == 1
        assert result.packets[0].value == large_data

    @pytest.mark.performance
    def test_parse_many_packets(self, base_perf_ns: int) -> None:
        """Test parsing performance with many fields."""
        # Create message with 1000 fields
        lines = [f"data: field_{i}_data" for i in range(1000)]
        raw_message = "\n".join(lines)

        start_time = time.perf_counter()
        result = SSEMessage.parse(raw_message, base_perf_ns)
        end_time = time.perf_counter()

        # Should parse quickly (less than 500ms for 1000 fields)
        assert (end_time - start_time) < 0.5
        assert result.perf_ns == base_perf_ns
        assert len(result.packets) == 1000


class TestInspectMessageForError:
    """Test suite for SSE error message inspection functionality."""

    @pytest.mark.parametrize(
        "raw_message",
        [
            'data: {"content": "Hello World"}\nevent: message\nid: msg_123',
            "event: message\n: This is a comment\ndata: content",
            'data: {"metadata": {"error": "not a response error"}}',
            'data: {"error": null}',
            'data: {"error": false}',
            'data: {"error": ""}',
            'data: {"error": {}}',
            'data: {"error": []}',
            'data: {"error": 0}',
            'data: {"error":',
            "data: [DONE]",
            ": This is just a comment",
            "",
        ],
    )
    def test_non_error_messages_pass_through(
        self, raw_message: str, base_perf_ns: int
    ) -> None:
        """Test that messages without error events pass through without raising."""
        message = SSEMessage.parse(raw_message, base_perf_ns)
        AsyncSSEStreamReader.inspect_message_for_error(message)

    @pytest.mark.parametrize(
        "raw_message,expected_error_text,expected_error_code",
        [
            param(
                'data: {"error":{"message":"Internal server error","type":"internal_server_error","param":null,"code":500}}',
                "Internal server error",
                500,
                id="object-error",
            ),
            param(
                'data: {"error":"Rate limit exceeded"}',
                "Rate limit exceeded",
                502,
                id="string-error",
            ),
            param(
                'data: {"error":42}',
                "42",
                502,
                id="other-error",
            ),
            param(
                'event: message\ndata: {"error":\ndata: {"message":"Service unavailable","code":503}}',
                "Service unavailable",
                503,
                id="multiline-data-error",
            ),
        ],
    )  # fmt: skip
    def test_data_error_payload_raises(
        self,
        raw_message: str,
        expected_error_text: str,
        expected_error_code: int,
        base_perf_ns: int,
    ) -> None:
        """Structured data error payloads raise with their message and code."""
        message = SSEMessage.parse(raw_message, base_perf_ns)

        with pytest.raises(SSEResponseError) as exc_info:
            AsyncSSEStreamReader.inspect_message_for_error(message)

        assert expected_error_text in str(exc_info.value)
        assert exc_info.value.error_code == expected_error_code

    @pytest.mark.parametrize(
        "code,expected_error_code",
        [
            param(399, 502, id="below-range"),
            param(400, 400, id="lower-bound"),
            param(599, 599, id="upper-bound"),
            param(600, 502, id="above-range"),
            param(True, 502, id="boolean"),
        ],
    )  # fmt: skip
    def test_data_error_code_validation(
        self, code: int | bool, expected_error_code: int, base_perf_ns: int
    ) -> None:
        """Only HTTP error status codes are preserved from data errors."""
        raw_payload = orjson.dumps(
            {"error": {"message": "Request failed", "code": code}}
        ).decode()
        message = SSEMessage.parse(f"data: {raw_payload}", base_perf_ns)

        with pytest.raises(SSEResponseError) as exc_info:
            AsyncSSEStreamReader.inspect_message_for_error(message)

        assert exc_info.value.error_code == expected_error_code

    @pytest.mark.parametrize(
        "raw_message,expected_error_text",
        [
            (
                "event: error\n: Authentication failed\ndata: {}",
                "Authentication failed",
            ),
            (
                "event: error\n: Rate limit exceeded\ndata: {}",
                "Rate limit exceeded",
            ),
            (
                "event: message\nevent: error\n: Multiple events error\ndata: {}",
                "Multiple events error",
            ),
            (
                "event: error\n: 你好世界 🚀 !@#$%^&*()\ndata: {}",
                "你好世界 🚀 !@#$%^&*()",
            ),
        ],
    )  # fmt: skip
    def test_error_event_with_comment(
        self, raw_message: str, expected_error_text: str, base_perf_ns: int
    ) -> None:
        """Test that error events with comments raise SSEResponseError with comment message."""
        message = SSEMessage.parse(raw_message, base_perf_ns)

        with pytest.raises(SSEResponseError) as exc_info:
            AsyncSSEStreamReader.inspect_message_for_error(message)

        assert expected_error_text in str(exc_info.value)
        assert exc_info.value.error_code == 502

    def test_error_event_without_comment_uses_structured_error(
        self, base_perf_ns: int
    ) -> None:
        """A structured error supplies the message and code when no comment exists."""
        raw_message = (
            'event: error\ndata: {"error":{"message":"Overloaded","code":429}}'
        )
        message = SSEMessage.parse(raw_message, base_perf_ns)

        with pytest.raises(SSEResponseError) as exc_info:
            AsyncSSEStreamReader.inspect_message_for_error(message)

        assert "Overloaded" in str(exc_info.value)
        assert "Unknown error" not in str(exc_info.value)
        assert exc_info.value.error_code == 429

    def test_error_event_comment_takes_precedence_over_structured_error(
        self, base_perf_ns: int
    ) -> None:
        """A named error comment remains authoritative when data also has an error."""
        raw_message = (
            "event: error\n: Gateway failure\n"
            'data: {"error":{"message":"Backend failure","code":429}}'
        )
        message = SSEMessage.parse(raw_message, base_perf_ns)

        with pytest.raises(SSEResponseError) as exc_info:
            AsyncSSEStreamReader.inspect_message_for_error(message)

        assert "Gateway failure" in str(exc_info.value)
        assert "Backend failure" not in str(exc_info.value)
        assert exc_info.value.error_code == 502

    def test_multi_packet_without_error_skips_data_assembly(
        self, base_perf_ns: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Normal multi-packet messages do not allocate combined data during inspection."""
        message = SSEMessage.parse(
            'event: message\ndata: {"content":"Hello"}\nid: msg-1', base_perf_ns
        )

        def fail_extract_data_content(self: SSEMessage) -> str:
            raise AssertionError("normal messages must not assemble data")

        monkeypatch.setattr(
            SSEMessage, "extract_data_content", fail_extract_data_content
        )

        AsyncSSEStreamReader.inspect_message_for_error(message)

    def test_error_event_with_multiple_comments_uses_first(
        self, base_perf_ns: int
    ) -> None:
        """Test that when multiple comment fields exist, first one is used."""
        raw_message = "event: error\n: First error\n: Second error\ndata: {}"
        message = SSEMessage.parse(raw_message, base_perf_ns)

        with pytest.raises(SSEResponseError) as exc_info:
            AsyncSSEStreamReader.inspect_message_for_error(message)

        assert "First error" in str(exc_info.value)
        assert "Second error" not in str(exc_info.value)

    @pytest.mark.parametrize(
        "raw_message",
        [
            param("event: ERROR\n: Error message", id="uppercase-value"),
            param("event: Error\n: Error message", id="titlecase-value"),
            param("Event: error\n: Error message", id="titlecase-field"),
        ],
    )  # fmt: skip
    def test_error_event_comparison_is_case_insensitive_raises(
        self, raw_message: str, base_perf_ns: int
    ) -> None:
        """Differently-cased error event names and values preserve legacy detection."""
        message = SSEMessage.parse(raw_message, base_perf_ns)

        with pytest.raises(SSEResponseError) as exc_info:
            AsyncSSEStreamReader.inspect_message_for_error(message)

        assert "Error message" in str(exc_info.value)
        assert exc_info.value.error_code == 502


@pytest.fixture
def create_mock_sse_iterator():
    """Factory fixture for creating mock SSE async iterators."""

    def _factory(*chunks: bytes):
        async def mock_async_iter():
            for chunk in chunks:
                yield chunk

        return mock_async_iter()

    return _factory


@pytest.mark.asyncio
async def test_sse_reader_preserves_unicode_in_named_event() -> None:
    payload = {"type": "response.output_text.delta", "delta": "a\u0085b\u2028c\u2029d"}
    body = (
        f"event: response.output_text.delta\ndata: {orjson.dumps(payload).decode()}\n\n"
    ).encode()

    async def chunks() -> AsyncIterator[bytes]:
        for byte in body:
            yield bytes([byte])

    messages = await AsyncSSEStreamReader(chunks()).read_complete_stream()

    assert len(messages) == 1
    assert messages[0].get_json() == payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        param("event: message\ndata: tok\u2028\n\n", id="delimited"),
        param("event: message\ndata: tok\u2028", id="no-final-delimiter"),
    ],
)  # fmt: skip
async def test_sse_reader_preserves_trailing_separator(body: str) -> None:
    async def chunks() -> AsyncIterator[bytes]:
        yield body.encode()

    messages = await AsyncSSEStreamReader(chunks()).read_complete_stream()

    assert [message.get_text() for message in messages] == ["tok\u2028"]


@pytest.mark.asyncio
async def test_sse_reader_preserves_trailing_form_feed_without_final_delimiter() -> (
    None
):
    async def chunks() -> AsyncIterator[bytes]:
        yield b"data: tok\x0c"

    messages = await AsyncSSEStreamReader(chunks()).read_complete_stream()

    assert [message.get_text() for message in messages] == ["tok\x0c"]


@pytest.mark.asyncio
class TestAsyncSSEStreamReaderParsing:
    """Tests for SSE stream reader buffer management and delimiter handling."""

    async def test_consumed_offset_avoids_memmove(
        self, create_mock_sse_iterator
    ) -> None:
        """Buffer compaction happens once per chunk, not per message."""
        reader = AsyncSSEStreamReader(
            create_mock_sse_iterator(
                b"data: msg1\n\ndata: msg2\n\ndata: msg3\n\n",
            )
        )
        messages = []
        async for msg in reader:
            messages.append(msg)

        assert len(messages) == 3
        assert messages[0].packets[0].value == "msg1"
        assert messages[1].packets[0].value == "msg2"
        assert messages[2].packets[0].value == "msg3"

    async def test_lf_delimiter_preferred_over_crlf(
        self, create_mock_sse_iterator
    ) -> None:
        """LF (\\n\\n) is checked before CRLF (\\r\\n\\r\\n)."""
        reader = AsyncSSEStreamReader(create_mock_sse_iterator(b"data: lf_first\n\n"))
        messages = await reader.read_complete_stream()
        assert len(messages) == 1
        assert messages[0].packets[0].value == "lf_first"

    async def test_crlf_delimiter_still_works(self, create_mock_sse_iterator) -> None:
        """CRLF (\\r\\n\\r\\n) delimiter is still supported as fallback."""
        reader = AsyncSSEStreamReader(
            create_mock_sse_iterator(b"data: crlf_msg\r\n\r\n")
        )
        messages = await reader.read_complete_stream()
        assert len(messages) == 1
        assert messages[0].packets[0].value == "crlf_msg"

    async def test_mixed_delimiters_in_separate_chunks(
        self, create_mock_sse_iterator
    ) -> None:
        """Stream with both LF and CRLF delimiters in separate chunks parses correctly.

        When CRLF and LF appear in the same buffer, the LF-first search may jump
        past a CRLF delimiter to a later LF. Separate chunks ensure compaction
        between chunks prevents this.
        """
        reader = AsyncSSEStreamReader(
            create_mock_sse_iterator(
                b"data: msg1\n\n",
                b"data: msg2\r\n\r\n",
                b"data: msg3\n\n",
            )
        )
        messages = await reader.read_complete_stream()
        assert len(messages) == 3
        assert messages[0].packets[0].value == "msg1"
        assert messages[1].packets[0].value == "msg2"
        assert messages[2].packets[0].value == "msg3"

    async def test_delimiter_spanning_chunks(self, create_mock_sse_iterator) -> None:
        """Delimiter split across chunk boundaries is detected correctly."""
        reader = AsyncSSEStreamReader(
            create_mock_sse_iterator(
                b"data: split",
                b"\n",
                b"\n",
                b"data: next\n\n",
            )
        )
        messages = await reader.read_complete_stream()
        assert len(messages) == 2
        assert messages[0].packets[0].value == "split"
        assert messages[1].packets[0].value == "next"

    async def test_empty_messages_skipped(self, create_mock_sse_iterator) -> None:
        """Empty messages between delimiters are skipped."""
        reader = AsyncSSEStreamReader(
            create_mock_sse_iterator(
                b"data: real\n\n\n\ndata: also_real\n\n",
            )
        )
        messages = await reader.read_complete_stream()
        assert len(messages) == 2

    async def test_remaining_data_without_final_delimiter(
        self, create_mock_sse_iterator
    ) -> None:
        """Data remaining after stream ends (no trailing delimiter) is parsed."""
        reader = AsyncSSEStreamReader(
            create_mock_sse_iterator(b"data: no_trailing_delim")
        )
        messages = await reader.read_complete_stream()
        assert len(messages) == 1
        assert messages[0].packets[0].value == "no_trailing_delim"

    async def test_many_small_chunks(self, create_mock_sse_iterator) -> None:
        """Stream delivered byte-by-byte still parses correctly."""
        full = b"data: byte_by_byte\n\n"
        reader = AsyncSSEStreamReader(
            create_mock_sse_iterator(*[bytes([b]) for b in full])
        )
        messages = await reader.read_complete_stream()
        assert len(messages) == 1
        assert messages[0].packets[0].value == "byte_by_byte"

    async def test_large_stream_many_messages(self, create_mock_sse_iterator) -> None:
        """Parsing a large number of messages stays correct (no offset drift)."""
        count = 500
        payload = b"".join(f"data: msg{i}\n\n".encode() for i in range(count))
        reader = AsyncSSEStreamReader(create_mock_sse_iterator(payload))
        messages = await reader.read_complete_stream()
        assert len(messages) == count
        assert messages[0].packets[0].value == "msg0"
        assert messages[-1].packets[0].value == f"msg{count - 1}"


@pytest.mark.asyncio
class TestAsyncSSEStreamReaderErrorHandling:
    """Test suite for AsyncSSEStreamReader integration with error handling."""

    async def test_read_complete_stream_success_no_errors(
        self, create_mock_sse_iterator
    ) -> None:
        """Test that read_complete_stream completes successfully when no errors."""
        reader = AsyncSSEStreamReader(
            create_mock_sse_iterator(
                b"data: Hello\n\n",
                b"event: message\ndata: World\n\n",
                b"data: [DONE]\n\n",
            )
        )
        messages = await reader.read_complete_stream()

        assert len(messages) == 3
        assert all(isinstance(msg, SSEMessage) for msg in messages)

    @pytest.mark.parametrize(
        "chunks,expected_error,expected_msg_count",
        [
            (
                (b"event: error\n: Rate limit exceeded\n\n",),
                "Rate limit exceeded",
                0,
            ),
            (
                (
                    b"data: Message 1\n\n",
                    b"event: error\n: Server overloaded\n\n",
                ),
                "Server overloaded",
                1,
            ),
            (
                (
                    b"data: Hello\n\n",
                    b"event: error\n: Connection timeout\ndata: {}\n\n",
                    b"data: Should not reach\n\n",
                ),
                "Connection timeout",
                1,
            ),
            (
                (
                    b'data: {"content": "Hello"}\n\n',
                    b'event: message\ndata: {"content": "World"}\n\n',
                    b"event: error\n: Authentication expired\ndata: {}\n\n",
                ),
                "Authentication expired",
                2,
            ),
        ],
    )
    async def test_stream_errors_at_various_positions(
        self,
        create_mock_sse_iterator,
        chunks: tuple[bytes, ...],
        expected_error: str,
        expected_msg_count: int,
    ) -> None:
        """Test error handling at different positions in the stream."""
        reader = AsyncSSEStreamReader(create_mock_sse_iterator(*chunks))

        if expected_msg_count == 0:
            # For read_complete_stream, error is raised immediately
            with pytest.raises(SSEResponseError) as exc_info:
                await reader.read_complete_stream()
            assert expected_error in str(exc_info.value)
        else:
            # For manual iteration, we can count messages before error
            messages = []
            with pytest.raises(SSEResponseError) as exc_info:
                async for message in reader:
                    AsyncSSEStreamReader.inspect_message_for_error(message)
                    messages.append(message)

            assert len(messages) == expected_msg_count
            assert expected_error in str(exc_info.value)


class TestSSEDelimiterCachingAndFastPath:
    """Tests for active delimiter caching and canonical single-line data fast path."""

    @pytest.mark.asyncio
    async def test_coalesced_crlf_stream_parses_all_events(
        self, create_mock_sse_iterator
    ) -> None:
        """Coalesced CRLF-delimited buffers parse every event accurately."""
        count = 256
        payload = b"".join(f'data: {{"i": {i}}}\r\n\r\n'.encode() for i in range(count))
        reader = AsyncSSEStreamReader(create_mock_sse_iterator(payload))
        messages = await reader.read_complete_stream()
        assert len(messages) == count
        assert messages[0].packets[0].value == '{"i": 0}'
        assert messages[-1].packets[0].value == f'{{"i": {count - 1}}}'

    @pytest.mark.asyncio
    async def test_crlf_split_delimiter_and_style_switch(
        self, create_mock_sse_iterator
    ) -> None:
        """Split CRLF delimiters and CRLF-to-LF transitions parse without losing events."""
        chunks = (
            b"data: one\r\n\r",
            b"\ndata: two\r\n\r\n",
            b"data: three\n\ndata: four\n\n",
        )
        reader = AsyncSSEStreamReader(create_mock_sse_iterator(*chunks))
        messages = await reader.read_complete_stream()
        assert [m.packets[0].value for m in messages] == ["one", "two", "three", "four"]

    @pytest.mark.asyncio
    async def test_canonical_fast_path_matches_generic_parser(
        self, create_mock_sse_iterator
    ) -> None:
        """Canonical and edge-case padding/UTF-8 frames match SSEMessage.parse."""
        frames = [
            b'data: {"ok": true}\n\n',
            b"data:   padded\t\n\n",
            b"data: \xc3\xa9\xe9\x9b\xaa\n\n",
            b"data: bad-\xff-utf8\n\n",
            b"data: \n\n",
            b"data:\n\n",
        ]
        reader = AsyncSSEStreamReader(create_mock_sse_iterator(*frames))
        messages = await reader.read_complete_stream()
        assert [m.packets[0].value for m in messages] == [
            '{"ok": true}',
            "padded",
            "é雪",
            "bad-\ufffd-utf8",
            "",
            "",
        ]

    @pytest.mark.asyncio
    async def test_mixed_crlf_and_lf_events_do_not_merge(
        self, create_mock_sse_iterator
    ) -> None:
        """CRLF keep-alive pings interleaved with LF events preserve every boundary."""
        chunks = (
            b": ping\r\n\r\n",
            b"data: A\n\ndata: B\n\n: ping\r\n\r\n",
        )
        reader = AsyncSSEStreamReader(create_mock_sse_iterator(*chunks))
        messages = await reader.read_complete_stream()
        assert len(messages) == 4
        assert [m.packets[0].value for m in messages] == ["ping", "A", "B", "ping"]

    @pytest.mark.asyncio
    async def test_mixed_lf_and_crlf_error_event_not_hidden(
        self, create_mock_sse_iterator
    ) -> None:
        """An LF-delimited error event before a CRLF event still raises SSEResponseError."""
        chunks = (
            b"data: one\r\n\r\n",
            b'data: {"error":{"message":"boom","code":500}}\n\ndata: three\r\n\r\n',
        )
        reader = AsyncSSEStreamReader(create_mock_sse_iterator(*chunks))
        with pytest.raises(SSEResponseError, match="boom"):
            await reader.read_complete_stream()

    @pytest.mark.asyncio
    async def test_mixed_lf_then_crlf_in_single_buffer_preserves_order(
        self, create_mock_sse_iterator
    ) -> None:
        """A CRLF event before an LF event in a single buffer parses separately."""
        chunks = (b"data: one\n\ndata: two\r\n\r\ndata: three\n\n",)
        reader = AsyncSSEStreamReader(create_mock_sse_iterator(*chunks))
        messages = await reader.read_complete_stream()
        assert [m.packets[0].value for m in messages] == ["one", "two", "three"]

    def test_find_next_delimiter_handles_overlapping_crlf_followed_by_lf(self) -> None:
        """Overlapping \\r\\n\\r\\n\\n selects the earlier CRLF delimiter at index 9."""
        assert _find_next_delimiter(bytearray(b"data: one\r\n\r\n\n"), 0, False) == (
            9,
            4,
            True,
        )

    @pytest.mark.asyncio
    async def test_trace_logging_tolerates_consumer_mutating_packets(
        self, create_mock_sse_iterator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Clearing msg.packets in a consumer must not break TRACE logging."""
        trace_calls: list[str] = []

        class _TraceLogger:
            is_trace_enabled = True

            def trace(self, msg: str) -> None:
                trace_calls.append(msg)

        monkeypatch.setattr(sse_utils, "_logger", _TraceLogger())
        chunks = (b"data: one\n\n", b"data: two\n\n", b"data: three\n\n")
        reader = AsyncSSEStreamReader(create_mock_sse_iterator(*chunks))
        seen: list[str | None] = []
        async for msg in reader:
            seen.append(msg.packets[0].value)
            msg.packets.clear()
        assert seen == ["one", "two", "three"]
        assert len(trace_calls) == 3
        assert "one" in trace_calls[0]

    @pytest.mark.asyncio
    async def test_fragmented_lf_event_does_not_repeat_lf_delimiter_scan(
        self, create_mock_sse_iterator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Incomplete LF chunks must not re-invoke _find_next_delimiter to rescan \\n\\n."""
        fallback_calls = 0
        orig_find = sse_utils._find_next_delimiter

        def spy_find(
            buffer: bytearray, scan_from: int, prefer_crlf: bool
        ) -> tuple[int, int, bool]:
            nonlocal fallback_calls
            fallback_calls += 1
            return orig_find(buffer, scan_from, prefer_crlf)

        monkeypatch.setattr(sse_utils, "_find_next_delimiter", spy_find)
        chunks = (
            b"data: " + b"A" * 16_384,
            b"B" * 16_384,
            b"C" * 16_384,
            b"D" * 16_384 + b"\n\n",
        )
        reader = AsyncSSEStreamReader(create_mock_sse_iterator(*chunks))
        messages = await reader.read_complete_stream()
        assert len(messages) == 1
        assert len(messages[0].packets[0].value) == 65_536
        assert fallback_calls == 0

    @pytest.mark.asyncio
    async def test_lf_match_with_embedded_cr_does_not_repeat_scans(
        self, create_mock_sse_iterator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An LF match whose prefix contains \\r reuses cr_idx without calling fallback."""
        lf_fallback_calls = 0
        orig_find = sse_utils._find_next_delimiter

        def spy_find(
            buffer: bytearray, scan_from: int, prefer_crlf: bool
        ) -> tuple[int, int, bool]:
            nonlocal lf_fallback_calls
            if not prefer_crlf:
                lf_fallback_calls += 1
            return orig_find(buffer, scan_from, prefer_crlf)

        monkeypatch.setattr(sse_utils, "_find_next_delimiter", spy_find)
        for payload in (
            b"data: " + b"A" * 16_384 + b"\r\n\r\n\n",
            b"event: msg\r\ndata: " + b"A" * 16_384 + b"\n\n",
        ):
            reader = AsyncSSEStreamReader(create_mock_sse_iterator(payload))
            messages = await reader.read_complete_stream()
            assert len(messages) == 1
            assert len(messages[0].packets[-1].value) == 16_384
        assert lf_fallback_calls == 0
