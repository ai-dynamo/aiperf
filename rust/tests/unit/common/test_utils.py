# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path

import orjson
import pytest

from aiperf.common.utils import load_json_str


@pytest.mark.parametrize("json_str", ['{"key": 1}', b'{"key": 1}'])
def test_load_json_str_decodes_valid_input(json_str: str | bytes) -> None:
    assert load_json_str(json_str) == {"key": 1}


def test_load_json_str_applies_validation_func() -> None:
    assert load_json_str('{"key": 1}', func=lambda data: {"value": data["key"]}) == {
        "value": 1
    }


class TestLoadJsonStrErrors:
    """Tests that load_json_str raises the original error for both str and bytes."""

    @pytest.mark.parametrize(
        "json_str",
        [
            pytest.param("{not valid json}", id="invalid-str"),
            pytest.param("", id="empty-str"),
            pytest.param(b"", id="empty-bytes"),
            pytest.param(b"not json", id="invalid-bytes"),
            pytest.param('{"key": ', id="truncated"),
            pytest.param('{"key": 1,}', id="trailing-comma"),
        ],
    )  # fmt: skip
    def test_invalid_input_raises_decode_error(self, json_str: str | bytes) -> None:
        with pytest.raises(orjson.JSONDecodeError):
            load_json_str(json_str)

    def test_validation_func_error_propagates(self) -> None:
        def fail(_: object) -> None:
            raise ValueError("bad data")

        with pytest.raises(ValueError, match="bad data"):
            load_json_str('{"key": 1}', func=fail)

    @pytest.mark.parametrize("json_str", ["x" * 201, b"\xff" * 201])
    def test_warning_is_bounded_and_attributed_to_caller(
        self, json_str: str | bytes, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            caplog.at_level(logging.WARNING, logger="aiperf.common.utils"),
            pytest.raises(orjson.JSONDecodeError),
        ):
            load_json_str(json_str)

        [record] = caplog.records
        assert Path(record.pathname) == Path(__file__)
        assert record.funcName == "test_warning_is_bounded_and_attributed_to_caller"
        snippet = (
            json_str[:200]
            if isinstance(json_str, str)
            else json_str[:200].decode("utf-8", errors="replace")
        )
        assert record.getMessage().startswith(
            f"Failed to parse JSON string: '{snippet}...' - "
        )
