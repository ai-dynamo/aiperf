# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64

import pytest
from pydantic import TypeAdapter, ValidationError

from tests.harness.record_models import BinaryResponse


@pytest.mark.parametrize("body", [bytes(range(256)), b"", b"valid utf-8", b"\xff\xfe"])
def test_binary_response_json_roundtrip(body: bytes) -> None:
    adapter = TypeAdapter(BinaryResponse)
    response = BinaryResponse(7, body, "application/octet-stream")
    encoded = adapter.dump_json(response)
    assert encoded == (
        b'{"perf_ns":7,"raw_bytes":"'
        + base64.urlsafe_b64encode(body)
        + b'","content_type":"application/octet-stream"}'
    )
    assert adapter.validate_json(encoded).raw_bytes == body
    assert response.get_text() is None
    assert response.get_json() is None


def test_binary_response_rejects_malformed_base64_and_extra_fields() -> None:
    adapter = TypeAdapter(BinaryResponse)
    with pytest.raises(ValidationError, match="bytes_invalid_encoding"):
        adapter.validate_json('{"perf_ns":7,"raw_bytes":"!!!"}')
    with pytest.raises(ValidationError):
        adapter.validate_json('{"perf_ns":7,"raw_bytes":"","text":"unexpected"}')
