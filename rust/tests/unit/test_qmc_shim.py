# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the private SciPy QMC protocol boundary."""

from __future__ import annotations

import hashlib
import sys
import types
import warnings
from typing import Any

import pytest


def _request(**overrides: Any) -> dict[str, Any]:
    value: dict[str, Any] = {
        "protocol_version": 1,
        "op": "sample",
        "request_id": "qmc-test",
        "sampler": "sobol",
        "samples": 4,
        "dimensions": 2,
        "seed": None,
        "scramble": False,
        "optimization": None,
    }
    value.update(overrides)
    return value


def test_request_decoder_rejects_duplicate_and_unknown_fields() -> None:
    from aiperf.qmc_shim import QmcProtocolError, decode_frame, validate_request

    with pytest.raises(QmcProtocolError, match="duplicate"):
        decode_frame(
            b'{"protocol_version":1,"op":"sample","request_id":"a","request_id":"b"}'
        )
    with pytest.raises(QmcProtocolError, match="unknown"):
        validate_request(_request(extra=True))


def test_request_rejects_oversized_coordinate_volume() -> None:
    from aiperf.qmc_shim import QmcProtocolError, validate_request

    with pytest.raises(QmcProtocolError, match="coordinate volume"):
        validate_request(_request(samples=1_048_576, dimensions=1_000))


def test_request_accepts_large_canonical_seed_and_full_sobol_dimension() -> None:
    from aiperf.qmc_shim import MAX_SOBOL_DIMENSIONS, QmcProtocolError, validate_request

    request = _request(
        dimensions=MAX_SOBOL_DIMENSIONS,
        seed="170141183460469231731687303715884105728",
    )
    assert validate_request(request)["seed"] == int(request["seed"])
    long_seed = _request(seed="1" + ("0" * 5000))
    assert validate_request(long_seed)["seed"] == 10**5000
    with pytest.raises(QmcProtocolError, match="canonical"):
        validate_request(_request(seed="01"))


def test_chunk_rows_keeps_one_row_batch_count_across_dimension_subchunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aiperf import qmc_shim

    original_encode = qmc_shim._encode

    def adversarial_encode(value: dict[str, Any]) -> bytes:
        if value.get("op") == "rows" and (
            value["width"] > 1 or (value["dimension_offset"] > 0 and value["count"] > 1)
        ):
            return b"x" * (qmc_shim.MAX_CHUNK_BYTES + 1)
        return original_encode(value)

    monkeypatch.setattr(qmc_shim, "_encode", adversarial_encode)
    rows = [
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7, 0.8],
        [0.9, 0.11, 0.12, 0.13],
    ]
    chunks = qmc_shim._chunk_rows(rows, "qmc-test")
    assert {chunk["count"] for chunk in chunks} == {1}
    assert [chunk["offset"] for chunk in chunks] == [0] * 4 + [1] * 4 + [2] * 4
    rebuilt = [[None] * 4 for _ in rows]
    for chunk in chunks:
        for index, row in enumerate(chunk["rows"]):
            start = chunk["dimension_offset"]
            rebuilt[chunk["offset"] + index][start : start + chunk["width"]] = row
    assert rebuilt == rows


def test_sobol_power_of_two_uses_random_base2_and_preserves_nullable_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aiperf import qmc_shim

    calls: dict[str, Any] = {}

    class Array:
        def __init__(self, count: int = 4) -> None:
            self.count = count

        def tolist(self) -> list[list[float]]:
            return [[0.0, 0.5] for _ in range(self.count)]

    class Sobol:
        def __init__(self, **kwargs: Any) -> None:
            calls["sobol"] = kwargs

        def random_base2(self, *, m: int) -> Array:
            calls["base2"] = m
            return Array()

        def random(self, *, n: int) -> Array:
            warnings.warn(
                "The balance properties of Sobol' points require n to be a power of 2.",
                UserWarning,
                stacklevel=2,
            )
            calls["random"] = n
            return Array(n)

    qmc = types.SimpleNamespace(Sobol=Sobol)
    stats = types.ModuleType("scipy.stats")
    stats.qmc = qmc  # type: ignore[attr-defined]
    scipy = types.ModuleType("scipy")
    scipy.stats = stats  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scipy", scipy)
    monkeypatch.setitem(sys.modules, "scipy.stats", stats)
    monkeypatch.setattr(
        qmc_shim.importlib.metadata,
        "version",
        lambda name: {"scipy": "1.18.1", "numpy": "2.5.2", "blake3": "1.0.9"}[name],
    )

    class Blake:
        def __init__(self) -> None:
            self.value = hashlib.blake2b(digest_size=32)

        def update(self, data: bytes) -> None:
            self.value.update(data)

        def hexdigest(self) -> str:
            return self.value.hexdigest()

    monkeypatch.setitem(sys.modules, "blake3", types.SimpleNamespace(blake3=Blake))

    responses = qmc_shim.QmcShim().handle(_request(seed=None))
    assert calls["sobol"] == {"d": 2, "scramble": False, "seed": None}
    assert calls["base2"] == 2
    assert "random" not in calls
    assert responses[0]["op"] == "ready"
    assert responses[-1]["mode"] == "random_base2"
    assert responses[-1]["count"] == 4
    assert [response["offset"] for response in responses[1:-1]] == [0]
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        non_power = qmc_shim.QmcShim().handle(_request(samples=3, seed=None))
    assert captured == []
    assert calls["random"] == 3
    assert non_power[-1]["mode"] == "random"


def test_latin_hypercube_uses_scipy_optimization_and_non_power_of_two_random(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aiperf import qmc_shim

    calls: dict[str, Any] = {}

    class Array:
        def tolist(self) -> list[list[float]]:
            return [[0.1], [0.2], [0.3]]

    class LatinHypercube:
        def __init__(self, **kwargs: Any) -> None:
            calls["lhs"] = kwargs

        def random(self, *, n: int) -> Array:
            calls["random"] = n
            return Array()

    qmc = types.SimpleNamespace(LatinHypercube=LatinHypercube)
    stats = types.ModuleType("scipy.stats")
    stats.qmc = qmc  # type: ignore[attr-defined]
    scipy = types.ModuleType("scipy")
    scipy.stats = stats  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scipy", scipy)
    monkeypatch.setitem(sys.modules, "scipy.stats", stats)
    monkeypatch.setattr(
        qmc_shim.importlib.metadata,
        "version",
        lambda name: {"scipy": "1.18.1", "numpy": "2.5.2", "blake3": "1.0.9"}[name],
    )
    monkeypatch.setitem(
        sys.modules,
        "blake3",
        types.SimpleNamespace(
            blake3=lambda: types.SimpleNamespace(
                update=lambda _data: None,
                hexdigest=lambda: "0" * 64,
            )
        ),
    )

    responses = qmc_shim.QmcShim().handle(
        _request(
            sampler="latin_hypercube",
            samples=3,
            dimensions=1,
            seed="7",
            scramble=True,
            optimization="random-cd",
        )
    )
    assert calls["lhs"] == {
        "d": 1,
        "scramble": True,
        "optimization": "random-cd",
        "seed": 7,
    }
    assert calls["random"] == 3
    assert responses[-1]["mode"] == "random"
