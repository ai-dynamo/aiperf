# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import Any

import pytest
from pytest import param

from aiperf.common.environment import Environment
from aiperf.common.scenario import get_scenario
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.config.loader.parsing import (
    coerce_value,
    normalize_http_url,
    normalize_http_urls,
    parse_file,
    parse_service_types,
    parse_str_as_numeric_dict,
    parse_str_or_dict_as_tuple_list,
    parse_str_or_list_of_positive_values,
)
from aiperf.plugin.enums import ServiceType


class TestParseFile:
    """Test suite for the parse_file function."""

    def test_parse_file_path_output_returns_same_path(self, tmp_path: Path) -> None:
        """Must be idempotent: re-applying to its own output must not raise.

        Regression: CLIConfig.input_file's BeforeValidator only accepted
        ``str`` input, so re-constructing a CLIConfig from an
        already-parsed ``cli.input_file`` (a Path, per the return type)
        raised "Expected a string, but got PosixPath" -- surfaced by
        _inert_dataset_flags's solo-reconstruction pattern
        (`_CLIConfig(**{field: getattr(cli, field)})`), which round-trips
        an already-validated field's value back through its own validator.
        """
        target = tmp_path / "pool.jsonl"
        target.touch()
        parsed = parse_file(str(target))
        assert parse_file(parsed) == parsed

    def test_parse_file_none_input_returns_none(self) -> None:
        assert parse_file(None) is None

    def test_parse_file_missing_path_raises_error(self) -> None:
        with pytest.raises(ValueError, match="not a valid file or directory"):
            parse_file("/no/such/path/here")


class TestCoerceValue:
    """Test suite for the coerce_value function."""

    @pytest.mark.parametrize(
        "input,expected",
        [
            ("1", 1),
            ("1.0", 1.0),
            ("true", True),
            ("false", False),
            ("none", None),
            ("null", None),
            ("0", 0),
            ("0.0", 0.0),
            ("-0.0", 0.0),
            (".5", 0.5),
            ("0.5", 0.5),
            ("-1", -1),
            ("-1.0", -1.0),
            ("-1.5", -1.5),
            ("Hello", "Hello"),
            ("", ""),
            ("NONE", None),
            ("NULL", None),
            ("True", True),
            ("False", False),
            ("-5s", "-5s"),
            ("-5.0s", "-5.0s"),
            ("127.0.0.1", "127.0.0.1"),
            ("127.0.0.1:8000", "127.0.0.1:8000"),
            ("a.b", "a.b"),
            ("a.b:c.d", "a.b:c.d"),
            (".b", ".b"),
            ("-.b", "-.b"),
            ("-.5", -0.5),
            ("-0.5", -0.5),
            ("32.b", "32.b"),
            ("-0", 0),
            ("0123", "0123"),
            ("-0123", "-0123"),
            ("0.0123", 0.0123),
        ],
    )
    def test_coerce_value(self, input: Any, expected: Any) -> None:
        assert coerce_value(input) == expected


class TestParseStrOrDictAsTupleList:
    """Test suite for the parse_str_or_dict_as_tuple_list function."""

    def test_empty_dict_input(self):
        """Test that empty dict input is returned unchanged."""
        result = parse_str_or_dict_as_tuple_list({})
        assert result == []

    @pytest.mark.parametrize(
        "input_list,expected",
        [
            (
                ["key1:value1", "key2:value2", "key3:false"],
                [("key1", "value1"), ("key2", "value2"), ("key3", False)],
            ),
            (["name:John", "age:30"], [("name", "John"), ("age", 30)]),
            (
                ["  key1  :  value1  ", "key2:value2"],
                [("key1", "value1"), ("key2", "value2")],
            ),
            (["single:item"], [("single", "item")]),
        ],
    )
    def test_list_input_converts_to_dict(self, input_list, expected):
        """Test that list input is converted to dict by splitting on colons."""
        result = parse_str_or_dict_as_tuple_list(input_list)
        assert result == expected

    def test_empty_list_input(self):
        """Test that empty list input returns empty dict."""
        result = parse_str_or_dict_as_tuple_list([])
        assert result == []

    @pytest.mark.parametrize(
        "json_string,expected",
        [
            (
                '{"key1": "value1", "key2": "value2"}',
                [("key1", "value1"), ("key2", "value2")],
            ),
            ('{"name": "John", "age": 30}', [("name", "John"), ("age", 30)]),
            ('{"nested": {"key": "value"}}', [("nested", {"key": "value"})]),
            ('{"empty": {}}', [("empty", {})]),
            ("{}", []),
        ],
    )
    def test_json_string_input_parses_correctly(self, json_string, expected):
        """Test that JSON string input is parsed correctly."""
        result = parse_str_or_dict_as_tuple_list(json_string)
        assert result == expected

    @pytest.mark.parametrize(
        "comma_separated_string,expected",
        [
            ("key1:value1,key2:value2", [("key1", "value1"), ("key2", "value2")]),
            ("name:John,age:30", [("name", "John"), ("age", 30)]),
            (
                "  key1  :  value1  ,  key2  :  value2  ",
                [("key1", "value1"), ("key2", "value2")],
            ),
            ("single:item", [("single", "item")]),
        ],
    )
    def test_comma_separated_string_input_converts_to_dict(
        self, comma_separated_string, expected
    ):
        """Test that comma-separated string input is converted to dict."""
        result = parse_str_or_dict_as_tuple_list(comma_separated_string)
        assert result == expected

    def test_empty_string_input(self):
        """Test that empty string input raises ValueError."""
        with pytest.raises(ValueError):
            parse_str_or_dict_as_tuple_list("")

    @pytest.mark.parametrize(
        "invalid_json",
        [
            '{"key1": "value1", "key2":}',  # Missing value
            '{"key1": "value1" "key2": "value2"}',  # Missing comma
            '{"key1": "value1",}',  # Trailing comma
            '{key1: "value1"}',  # Unquoted key
            '{"key1": value1}',  # Unquoted value
            "{invalid json}",  # Invalid JSON
        ],
    )
    def test_invalid_json_string_raises_value_error(self, invalid_json):
        """Test that invalid JSON string raises ValueError."""
        with pytest.raises(ValueError, match="must be a valid JSON string"):
            parse_str_or_dict_as_tuple_list(invalid_json)

    @pytest.mark.parametrize(
        "invalid_list",
        [
            ["key1_no_colon"],  # Missing colon
            ["key1:value1", "key2_no_colon"],  # One valid, one invalid
        ],
    )
    def test_invalid_list_format_raises_value_error(self, invalid_list):
        """Test that list with invalid format raises ValueError."""
        with pytest.raises(ValueError):
            parse_str_or_dict_as_tuple_list(invalid_list)

    @pytest.mark.parametrize(
        "invalid_string",
        [
            "key1_no_colon",  # Missing colon
            "key1:value1,key2_no_colon",  # One valid, one invalid
        ],
    )
    def test_invalid_string_format_raises_value_error(self, invalid_string):
        """Test that string with invalid format raises ValueError."""
        with pytest.raises(ValueError):
            parse_str_or_dict_as_tuple_list(invalid_string)

    @pytest.mark.parametrize(
        "invalid_input",
        [
            123,  # Integer
            12.34,  # Float
            True,  # Boolean
            object(),  # Object
        ],
    )
    def test_invalid_input_type_raises_value_error(self, invalid_input):
        """Test that invalid input types raise ValueError."""
        with pytest.raises(ValueError, match="must be a valid string, list, or dict"):
            parse_str_or_dict_as_tuple_list(invalid_input)

    @pytest.mark.parametrize(
        "input_value,expected",
        [
            # String with multiple colons
            (
                "key1:value1:extra,key2:value2",
                [("key1", "value1:extra"), ("key2", "value2")],
            ),
            # List with multiple colons
            (
                ["key1:value1:extra", "key2:value2"],
                [("key1", "value1:extra"), ("key2", "value2")],
            ),
            # URL with port
            ("url:http://example.com:8080", [("url", "http://example.com:8080")]),
            # Multiple entries with colons in values (timestamps, ports, etc)
            (
                "server:localhost:8080,time:12:30:45,status:active",
                [
                    ("server", "localhost:8080"),
                    ("time", "12:30:45"),
                    ("status", "active"),
                ],
            ),
        ],
    )
    def test_values_can_contain_colons(self, input_value, expected):
        """Test that values can contain colons (URLs, timestamps, etc)."""
        result = parse_str_or_dict_as_tuple_list(input_value)
        assert result == expected

    def test_whitespace_handling_in_string_input(self):
        """Test that whitespace is properly trimmed in string input."""
        result = parse_str_or_dict_as_tuple_list(
            "  key1  :  value1  ,  key2  :  value2  "
        )
        expected = [("key1", "value1"), ("key2", "value2")]
        assert result == expected

    def test_whitespace_handling_in_list_input(self):
        """Test that whitespace is properly trimmed in list input."""
        result = parse_str_or_dict_as_tuple_list(
            ["  key1  :  value1  ", "  key2  :  value2  "]
        )
        expected = [("key1", "value1"), ("key2", "value2")]
        assert result == expected

    def test_json_string_with_complex_data_types(self):
        """Test JSON string with complex data types."""
        complex_json = '{"string": "value", "number": 42, "boolean": true, "null": null, "array": [1, 2, 3]}'
        result = parse_str_or_dict_as_tuple_list(complex_json)
        expected = [
            ("string", "value"),
            ("number", 42),
            ("boolean", True),
            ("null", None),
            ("array", [1, 2, 3]),
        ]
        assert result == expected

    def test_error_message_contains_input_for_invalid_json(self):
        """Test that error message contains the input for invalid JSON."""
        invalid_json = '{"invalid": json}'
        with pytest.raises(ValueError) as exc_info:
            parse_str_or_dict_as_tuple_list(invalid_json)
        assert invalid_json in str(exc_info.value)

    def test_error_message_contains_input_for_invalid_type(self):
        """Test that error message contains the input for invalid types."""
        invalid_input = 123
        with pytest.raises(ValueError) as exc_info:
            parse_str_or_dict_as_tuple_list(invalid_input)
        assert "123" in str(exc_info.value)

    def test_none_input_returns_none(self):
        """Test that none input returns none."""
        result = parse_str_or_dict_as_tuple_list(None)
        assert result is None

    @pytest.mark.parametrize(
        "input_list,expected",
        [
            (
                [["temperature", 0.1], ["max_tokens", 150]],
                [("temperature", 0.1), ("max_tokens", 150)],
            ),
            (
                [("temperature", 0.1), ("max_tokens", 150)],
                [("temperature", 0.1), ("max_tokens", 150)],
            ),
            (
                [("key1", "value1"), ("key2", 123), ("key3", True)],
                [("key1", "value1"), ("key2", 123), ("key3", True)],
            ),
        ],
    )
    def test_list_of_key_value_pairs_input(self, input_list, expected):
        """Test that a list of key-value pairs (lists/tuples) is converted correctly to a list of tuples."""
        result = parse_str_or_dict_as_tuple_list(input_list)
        assert result == expected
        # Make sure that the result is the same when parsed again.
        result2 = parse_str_or_dict_as_tuple_list(result)
        assert result2 == expected

    @pytest.mark.parametrize(
        "input_value",
        [
            '{"reasoning_effort":"none","literal_null":"null","flag":"true","count":"42"}',
            {
                "reasoning_effort": "none",
                "literal_null": "null",
                "flag": "true",
                "count": "42",
            },
            [
                ("reasoning_effort", "none"),
                ("literal_null", "null"),
                ("flag", "true"),
                ("count", "42"),
            ],
        ],
    )
    def test_parsed_values_keep_literal_strings(self, input_value: Any) -> None:
        expected = [
            ("reasoning_effort", "none"),
            ("literal_null", "null"),
            ("flag", "true"),
            ("count", "42"),
        ]
        assert parse_str_or_dict_as_tuple_list(input_value) == expected

    def test_raw_key_value_strings_still_coerce(self) -> None:
        assert parse_str_or_dict_as_tuple_list("flag:true,count:42,unset:none") == [
            ("flag", True),
            ("count", 42),
            ("unset", None),
        ]

    def test_cli_config_round_trip_preserves_json_strings(self) -> None:
        config = CLIConfig(
            model_names=["m"],
            urls=["http://localhost:8000"],
            extra_inputs=['{"reasoning_effort":"none"}'],
            headers=['{"X-Test":"none"}'],
        )

        assert config.extra_inputs == [("reasoning_effort", "none")]
        assert config.headers == [("X-Test", "none")]

        restored = CLIConfig.model_validate(config.model_dump())
        assert restored.extra_inputs == config.extra_inputs
        assert restored.headers == config.headers


class TestParseStrOrListOfPositiveValues:
    """Test suite for the parse_str_or_list_of_positive_values function."""

    @pytest.mark.parametrize(
        "input_value,expected",
        [
            ("1,2,3", [1, 2, 3]),
            ([1, 2, 3], [1, 2, 3]),
            (["1", "2", "3"], [1, 2, 3]),
            ("1.5,2.0,3.25", [1.5, 2.0, 3.25]),
            (["1.5", "2.0", "3.25"], [1.5, 2.0, 3.25]),
            ([1.5, 2.0, 3.25], [1.5, 2.0, 3.25]),
            (["1", "2.5", "3"], [1, 2.5, 3]),
            ("1e2,2e2", [100.0, 200.0]),
            (["1e2", "2e2"], [100.0, 200.0]),
            (["1.0", "1e2", "2.5"], [1.0, 100.0, 2.5]),
        ],
    )
    def test_valid_inputs(self, input_value, expected):
        result = parse_str_or_list_of_positive_values(input_value)
        assert result == expected

    @pytest.mark.parametrize(
        "invalid_input",
        [
            "0,-1,2",  # Zero and negative
            [0, 1, 2],  # Zero
            [-1, 2, 3],  # Negative
            ["-1", "2", "3"],  # Negative string
            "a,b,c",  # Non-numeric
            ["1", "foo", "3"],  # Mixed valid/invalid
        ],
    )
    def test_invalid_inputs_raise_value_error(self, invalid_input):
        with pytest.raises(ValueError):
            parse_str_or_list_of_positive_values(invalid_input)

    def test_none_input_raises_value_error(self):
        """Test that None input raises ValueError with clear message."""
        with pytest.raises(
            ValueError, match="input must be a string or list of strings, not None"
        ):
            parse_str_or_list_of_positive_values(None)

    def test_parse_str_as_numeric_dict_simple(self):
        assert parse_str_as_numeric_dict(
            "request_latency:250 inter_token_latency:10"
        ) == {
            "request_latency": 250.0,
            "inter_token_latency": 10.0,
        }

    @pytest.mark.parametrize(
        "error_message,pattern",
        [
            ("", "expected space-separated 'key:value' pairs"),
            ("   ", "expected space-separated 'key:value' pairs"),
            (123, "expected a string"),
            ("request_latency250", "not in 'key:value'"),
            ("a:", "empty value"),
            (":1", "empty key"),
            ("a:b", "must be numeric"),
            ("a:1 badpair b:2", "not in 'key:value'"),
        ],
    )
    def test_parse_str_as_numeric_dict_error_param(self, error_message, pattern):
        with pytest.raises(ValueError, match=pattern):
            parse_str_as_numeric_dict(error_message)

    def test_parse_str_as_numeric_dict_passthrough_dict(self):
        # Already-parsed dict[str, float] (e.g., from model_dump/model_validate round-trip) passes through unchanged
        # Valid example: {"time_to_first_token": 50.0, "request_latency": 250.0}
        parsed = {"time_to_first_token": 50.0, "request_latency": 250.0}
        assert parse_str_as_numeric_dict(parsed) == parsed

    def test_parse_str_as_numeric_dict_invalid_dict_raises(self):
        with pytest.raises(ValueError, match="goodput dict values must be numeric"):
            parse_str_as_numeric_dict({"time_to_first_token": "fast"})


class TestNormalizeHttpUrl:
    """Tests for normalize_http_url and normalize_http_urls."""

    @pytest.mark.parametrize(
        "given,expected",
        [
            pytest.param(
                "http://localhost:8000",
                "http://localhost:8000",
                id="http_scheme_passes_through",
            ),
            pytest.param(
                "https://example.com",
                "https://example.com",
                id="https_scheme_passes_through",
            ),
            pytest.param(
                "https://example.com:8443/path",
                "https://example.com:8443/path",
                id="https_with_port_and_path",
            ),
            pytest.param(
                "localhost:8000",
                "http://localhost:8000",
                id="bare_host_port_gets_http",
            ),
            pytest.param(
                "127.0.0.1:8000",
                "http://127.0.0.1:8000",
                id="ipv4_host_port_gets_http",
            ),
            pytest.param(
                "example.com",
                "http://example.com",
                id="bare_hostname_gets_http",
            ),
            pytest.param(
                "httpbin.org",
                "http://httpbin.org",
                id="hostname_starting_with_http_letters_still_normalized",
            ),
            pytest.param(
                "HTTP://host:8000",
                "HTTP://host:8000",
                id="uppercase_scheme_preserved_not_corrupted",
            ),
            pytest.param(
                "Https://example.com",
                "Https://example.com",
                id="mixed_case_scheme_preserved_not_corrupted",
            ),
            pytest.param(
                "ftp://host",
                "ftp://host",
                id="non_http_scheme_preserved_not_corrupted",
            ),
            pytest.param(
                "ws://host:8080/socket",
                "ws://host:8080/socket",
                id="websocket_scheme_preserved_not_corrupted",
            ),
        ],
    )
    def test_normalize_http_url(self, given: str, expected: str) -> None:
        assert normalize_http_url(given) == expected

    def test_normalize_http_urls_applies_to_each_element(self) -> None:
        urls = ["http://server1:8000", "server2:8000", "https://server3"]
        assert normalize_http_urls(urls) == [
            "http://server1:8000",
            "http://server2:8000",
            "https://server3",
        ]

    def test_normalize_http_urls_empty_list_returns_empty(self) -> None:
        assert normalize_http_urls([]) == []


class TestParseServiceTypes:
    """parse_service_types accepts its own output, which Environment.defaults() re-validates."""

    @pytest.mark.parametrize(
        "value",
        [
            param("worker,records-manager", id="csv-string"),
            param(["worker", "records_manager"], id="list"),
            param({"worker", "records_manager"}, id="set"),
            param(("worker", "records_manager"), id="tuple"),
        ],
    )  # fmt: skip
    def test_parse_service_types_supported_input_returns_service_type_set(
        self, value: Any
    ) -> None:
        expected = {ServiceType.WORKER, ServiceType.RECORDS_MANAGER}
        assert parse_service_types(value) == expected

    def test_parse_service_types_parsed_set_returns_same_set(self) -> None:
        parsed = parse_service_types("worker,records-manager")
        assert parse_service_types(parsed) == parsed

    def test_parse_service_types_none_returns_none(self) -> None:
        assert parse_service_types(None) is None

    @pytest.mark.parametrize(
        "field",
        [
            param("DEBUG_SERVICES", id="debug"),
            param("TRACE_SERVICES", id="trace"),
        ],
    )  # fmt: skip
    def test_environment_defaults_agentx_service_types_env_set_keeps_value(
        self, monkeypatch: pytest.MonkeyPatch, field: str
    ) -> None:
        monkeypatch.setenv(f"AIPERF_DEV_{field}", "worker")
        env = type(Environment)()
        with env.defaults(get_scenario("agentx").environment_defaults):
            value = getattr(env.DEV, field)
        assert value == {ServiceType.WORKER}
