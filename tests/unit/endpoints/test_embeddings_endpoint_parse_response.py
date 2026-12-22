# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for EmbeddingsEndpoint parse_response functionality."""

from base64 import b64encode
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

from aiperf.common.enums import ModelSelectionStrategy
from aiperf.common.models.model_endpoint_info import (
    EndpointInfo,
    ModelEndpointInfo,
    ModelInfo,
    ModelListInfo,
)
from aiperf.common.models.record_models import (
    EmbeddingResponseData,
    InferenceServerResponse,
)
from aiperf.endpoints.openai_embeddings import EmbeddingsEndpoint
from aiperf.plugin.enums import EndpointType


class TestEmbeddingsEndpointParseResponse:
    """Tests for EmbeddingsEndpoint parse_response functionality."""

    @pytest.fixture
    def endpoint(self):
        """Create an EmbeddingsEndpoint instance for parsing tests."""
        return self._endpoint()

    @staticmethod
    def _endpoint(extra: list[tuple[str, str]] | None = None) -> EmbeddingsEndpoint:
        model_endpoint = ModelEndpointInfo(
            models=ModelListInfo(
                models=[ModelInfo(name="embeddings-model")],
                model_selection_strategy=ModelSelectionStrategy.ROUND_ROBIN,
            ),
            endpoint=EndpointInfo(
                type=EndpointType.EMBEDDINGS,
                base_url="http://localhost:8000",
                extra=extra or [],
            ),
        )
        with patch("aiperf.plugin.plugins.get_class") as mock_transport:
            mock_transport.return_value = MagicMock()
            return EmbeddingsEndpoint(model_endpoint=model_endpoint)

    def test_parse_response_base64_embeddings(
        self, endpoint: EmbeddingsEndpoint
    ) -> None:
        """Decode little-endian float32 vectors from the OpenAI response."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [
                {"object": "embedding", "embedding": "AACAPwAAIMA=", "index": 0},
                {"object": "embedding", "embedding": [0.5, 2.0], "index": 1},
            ]
        }

        parsed = endpoint.parse_response(mock_response)

        assert parsed is not None
        assert parsed.data.embeddings == [[1.0, -2.5], [0.5, 2.0]]

    @pytest.mark.parametrize("encoded", ["AACAPw!AAIMA=", "AQID"])
    def test_parse_response_rejects_invalid_base64_embedding(
        self, endpoint: EmbeddingsEndpoint, encoded: str
    ) -> None:
        """Reject malformed base64 and payloads that cannot contain float32 vectors."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.get_json.return_value = {
            "data": [{"object": "embedding", "embedding": encoded}]
        }

        with pytest.raises(ValueError, match="Invalid base64 float32 embedding"):
            endpoint.parse_response(mock_response)

    @pytest.mark.parametrize(
        ("extra", "raw", "expected"),
        [
            pytest.param(
                [("embed_dtype", "float16")],
                np.array([1.0, -2.5], dtype="<f2").tobytes(),
                [1.0, -2.5],
                id="vllm-float16",
            ),
            pytest.param(
                [("embed_dtype", "float16"), ("endianness", "big")],
                np.array([1.0, -2.5], dtype=">f2").tobytes(),
                [1.0, -2.5],
                id="vllm-float16-big-endian",
            ),
            pytest.param(
                [("endianness", "big")],
                np.array([1.0, -2.5], dtype=">f4").tobytes(),
                [1.0, -2.5],
                id="vllm-float32-big-endian",
            ),
            pytest.param(
                [("embed_dtype", "bfloat16")],
                np.array([0x3F80, 0xC020], dtype="<u2").tobytes(),
                [1.0, -2.5],
                id="vllm-bfloat16",
            ),
            pytest.param(
                [("embedding_type", "int8")],
                bytes([1, 255]),
                [1, -1],
                id="nim-int8",
            ),
            pytest.param(
                [("embedding_type", "uint8")],
                bytes([1, 255]),
                [1, 255],
                id="nim-uint8",
            ),
        ],
    )
    def test_parse_response_base64_embedding_follows_requested_format(
        self, extra: list[tuple[str, str]], raw: bytes, expected: list[float]
    ) -> None:
        """Decode base64 vectors with the element type and byte order requested."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [{"object": "embedding", "embedding": b64encode(raw).decode()}]
        }

        parsed = self._endpoint(extra).parse_response(mock_response)

        assert parsed is not None
        assert parsed.data.embeddings == [expected]

    @pytest.mark.parametrize(
        "extra",
        [
            pytest.param([("embed_dtype", "fp8_e4m3")], id="vllm-fp8"),
            pytest.param([("embedding_type", "binary")], id="nim-packed-bits"),
            pytest.param([("endianness", "middle")], id="unknown-endianness"),
        ],
    )
    def test_parse_response_rejects_unsupported_base64_format(
        self, extra: list[tuple[str, str]]
    ) -> None:
        """Fail on base64 formats that cannot be read as plain numbers."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.get_json.return_value = {
            "data": [{"object": "embedding", "embedding": "AACAPwAAIMA="}]
        }

        with pytest.raises(ValueError, match="Unsupported base64 embedding format"):
            self._endpoint(extra).parse_response(mock_response)

    def test_unsupported_base64_format_does_not_affect_float_lists(self) -> None:
        """Responses that return float lists ignore the base64 format options."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [{"object": "embedding", "embedding": [0.5, 2.0]}]
        }

        parsed = self._endpoint([("embed_dtype", "fp8_e4m3")]).parse_response(
            mock_response
        )

        assert parsed is not None
        assert parsed.data.embeddings == [[0.5, 2.0]]

    def test_parse_response_single_embedding(self, endpoint):
        """Test parsing response with single embedding."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [
                {
                    "object": "embedding",
                    "embedding": [0.1, 0.2, 0.3, 0.4, 0.5],
                    "index": 0,
                }
            ]
        }

        parsed = endpoint.parse_response(mock_response)

        assert parsed is not None
        assert parsed.perf_ns == 123456789
        assert isinstance(parsed.data, EmbeddingResponseData)
        assert len(parsed.data.embeddings) == 1
        assert parsed.data.embeddings[0] == [0.1, 0.2, 0.3, 0.4, 0.5]

    def test_parse_response_multiple_embeddings(self, endpoint):
        """Test parsing response with multiple embeddings."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [
                {"object": "embedding", "embedding": [0.1, 0.2, 0.3], "index": 0},
                {"object": "embedding", "embedding": [0.4, 0.5, 0.6], "index": 1},
                {"object": "embedding", "embedding": [0.7, 0.8, 0.9], "index": 2},
            ]
        }

        parsed = endpoint.parse_response(mock_response)

        assert parsed is not None
        assert len(parsed.data.embeddings) == 3
        assert parsed.data.embeddings[0] == [0.1, 0.2, 0.3]
        assert parsed.data.embeddings[1] == [0.4, 0.5, 0.6]
        assert parsed.data.embeddings[2] == [0.7, 0.8, 0.9]

    def test_parse_response_large_dimensional_embedding(self, endpoint):
        """Test parsing high-dimensional embedding vectors."""
        embedding_vector = [
            float(i) / 1000 for i in range(1536)
        ]  # 1536-dim like OpenAI
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [{"object": "embedding", "embedding": embedding_vector, "index": 0}]
        }

        parsed = endpoint.parse_response(mock_response)

        assert parsed is not None
        assert len(parsed.data.embeddings[0]) == 1536

    def test_parse_response_empty_data_array(self, endpoint):
        """Test parsing response with empty data array."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {"data": []}

        parsed = endpoint.parse_response(mock_response)

        assert parsed is None

    def test_parse_response_no_data_key(self, endpoint):
        """Test parsing response without data key."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {}

        parsed = endpoint.parse_response(mock_response)

        assert parsed is None

    def test_parse_response_missing_embedding_field(self, endpoint):
        """Test parsing when embedding field is missing."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [{"object": "embedding", "index": 0}]
        }

        parsed = endpoint.parse_response(mock_response)

        # No valid embeddings, should return None
        assert parsed is None

    def test_parse_response_null_embedding(self, endpoint):
        """Test parsing when embedding is None."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [{"object": "embedding", "embedding": None, "index": 0}]
        }

        parsed = endpoint.parse_response(mock_response)

        assert parsed is None

    def test_parse_response_filters_null_embeddings(self, endpoint):
        """Test that None embeddings are filtered out."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [
                {"object": "embedding", "embedding": [0.1, 0.2], "index": 0},
                {"object": "embedding", "embedding": None, "index": 1},
                {"object": "embedding", "embedding": [0.3, 0.4], "index": 2},
            ]
        }

        parsed = endpoint.parse_response(mock_response)

        assert parsed is not None
        assert len(parsed.data.embeddings) == 2
        assert parsed.data.embeddings[0] == [0.1, 0.2]
        assert parsed.data.embeddings[1] == [0.3, 0.4]

    def test_parse_response_invalid_object_type_raises(self, endpoint):
        """Test that invalid object type raises ValueError."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [
                {"object": "embedding", "embedding": [0.1, 0.2]},
                {"object": "wrong_type", "embedding": [0.3, 0.4]},
            ]
        }

        with pytest.raises(ValueError, match="invalid list"):
            endpoint.parse_response(mock_response)

    def test_parse_response_mixed_invalid_objects_raises(self, endpoint):
        """Test that mixed valid/invalid objects raises ValueError."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [
                {"object": "embedding", "embedding": [0.1]},
                "not a dict",  # Invalid item
            ]
        }

        with pytest.raises(ValueError, match="invalid list"):
            endpoint.parse_response(mock_response)

    def test_parse_response_no_json(self, endpoint):
        """Test parsing when get_json returns None."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = None

        parsed = endpoint.parse_response(mock_response)

        assert parsed is None

    def test_parse_response_zero_dimensional_embedding(self, endpoint):
        """Test parsing embedding with zero dimensions (edge case)."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [{"object": "embedding", "embedding": [], "index": 0}]
        }

        parsed = endpoint.parse_response(mock_response)

        assert parsed is not None
        assert len(parsed.data.embeddings) == 1
        assert parsed.data.embeddings[0] == []

    def test_parse_response_negative_values(self, endpoint):
        """Test parsing embeddings with negative values."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [
                {
                    "object": "embedding",
                    "embedding": [-0.5, -0.3, 0.2, -0.1, 0.4],
                    "index": 0,
                }
            ]
        }

        parsed = endpoint.parse_response(mock_response)

        assert parsed is not None
        assert parsed.data.embeddings[0] == [-0.5, -0.3, 0.2, -0.1, 0.4]

    def test_parse_response_preserves_order(self, endpoint):
        """Test that embeddings order is preserved."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [
                {"object": "embedding", "embedding": [1.0], "index": 2},
                {"object": "embedding", "embedding": [2.0], "index": 0},
                {"object": "embedding", "embedding": [3.0], "index": 1},
            ]
        }

        parsed = endpoint.parse_response(mock_response)

        assert parsed is not None
        # Order should match data array order, not index field
        assert parsed.data.embeddings[0] == [1.0]
        assert parsed.data.embeddings[1] == [2.0]
        assert parsed.data.embeddings[2] == [3.0]

    def test_parse_response_extra_fields_ignored(self, endpoint):
        """Test that extra fields in response are ignored."""
        mock_response = Mock(spec=InferenceServerResponse)
        mock_response.perf_ns = 123456789
        mock_response.get_json.return_value = {
            "data": [
                {
                    "object": "embedding",
                    "embedding": [0.1, 0.2],
                    "index": 0,
                    "extra_field": "ignored",
                    "another_field": 123,
                }
            ],
            "model": "text-embedding-ada-002",
            "usage": {"prompt_tokens": 10, "total_tokens": 10},
        }

        parsed = endpoint.parse_response(mock_response)

        assert parsed is not None
        assert parsed.data.embeddings[0] == [0.1, 0.2]
