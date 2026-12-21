# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private bounded SciPy Sobol/Latin-hypercube numerical kernel.

The native parent owns Config-v2 parsing, dimension mapping, static graph
construction, execution, and artifacts.  This module receives only the typed
unit-cube sampling request and returns bounded ordered chunks.  It never reads
authoring documents or starts an AIPerf run.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import struct
import sys
import warnings
from pathlib import Path
from typing import Any, Final, NoReturn

PROTOCOL_VERSION: Final = 1
MAX_FRAME_BYTES: Final = 1024 * 1024
MAX_SAMPLES: Final = 1_048_576
MAX_SOBOL_DIMENSIONS: Final = 21_201
MAX_COORDINATES: Final = 16_777_216
MAX_DIMENSIONS: Final = MAX_COORDINATES
MAX_SEED_DIGITS: Final = MAX_FRAME_BYTES - 4096
MAX_STRING_BYTES: Final = 4096
MAX_ERROR_BYTES: Final = 8192
MAX_CHUNK_BYTES: Final = 512 * 1024
_MODULE: Final = Path(__file__)


class QmcProtocolError(ValueError):
    """One closed-protocol failure safe to return to the native parent."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _reject_constant(value: str) -> NoReturn:
    raise QmcProtocolError("invalid_json", f"non-finite JSON number {value!r}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise QmcProtocolError("invalid_json", f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def decode_frame(frame: bytes) -> dict[str, Any]:
    """Decode one bounded object and reject duplicate/non-finite JSON."""
    if len(frame) > MAX_FRAME_BYTES:
        raise QmcProtocolError("frame_too_large", "QMC frame exceeds 1048576 bytes")
    try:
        value = json.loads(
            frame.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except UnicodeDecodeError as error:
        raise QmcProtocolError("invalid_json", "QMC frame is not UTF-8") from error
    except json.JSONDecodeError as error:
        raise QmcProtocolError("invalid_json", "QMC frame is not valid JSON") from error
    if not isinstance(value, dict):
        raise QmcProtocolError("invalid_json", "QMC frame must be one JSON object")
    return value


def _encode(value: dict[str, Any]) -> bytes:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise QmcProtocolError(
            "invalid_response", "QMC response is not JSON-safe"
        ) from error
    if len(encoded) > MAX_FRAME_BYTES:
        raise QmcProtocolError("frame_too_large", "QMC frame exceeds 1048576 bytes")
    return encoded


def _expect_exact(value: dict[str, Any], expected: set[str]) -> None:
    actual = set(value)
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        detail: list[str] = []
        if missing:
            detail.append(f"missing {sorted(missing)!r}")
        if extra:
            detail.append(f"unknown {sorted(extra)!r}")
        raise QmcProtocolError("invalid_request", "; ".join(detail))


def _bounded_string(value: Any, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value.encode("utf-8")) > MAX_STRING_BYTES
    ):
        raise QmcProtocolError(
            "invalid_request", f"{name} must be a bounded non-empty string"
        )
    return value


def _bounded_integer(value: Any, name: str, lower: int, upper: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not lower <= value <= upper
    ):
        raise QmcProtocolError(
            "invalid_request", f"{name} must be an integer in [{lower}, {upper}]"
        )
    return value


def _seed_integer(seed: str) -> int:
    """Convert a bounded decimal seed without inheriting Python's global digit cap."""
    try:
        return int(seed)
    except ValueError as error:
        setter = getattr(sys, "set_int_max_str_digits", None)
        getter = getattr(sys, "get_int_max_str_digits", None)
        if setter is None or getter is None:
            raise QmcProtocolError(
                "invalid_request", "seed exceeds interpreter integer limits"
            ) from error
        previous = getter()
        try:
            setter(len(seed) + 1)
            return int(seed)
        except ValueError as conversion_error:
            raise QmcProtocolError(
                "invalid_request", "seed exceeds interpreter integer limits"
            ) from conversion_error
        finally:
            setter(previous)


def validate_request(request: dict[str, Any]) -> dict[str, Any]:
    """Validate the exact request shape and return the normalized object."""
    _expect_exact(
        request,
        {
            "protocol_version",
            "op",
            "request_id",
            "sampler",
            "samples",
            "dimensions",
            "seed",
            "scramble",
            "optimization",
        },
    )
    if request["protocol_version"] != PROTOCOL_VERSION:
        raise QmcProtocolError(
            "unsupported_version", "unsupported QMC protocol version"
        )
    if request["op"] != "sample":
        raise QmcProtocolError("invalid_request", "unsupported QMC operation")
    request_id = _bounded_string(request["request_id"], "request_id")
    sampler = request["sampler"]
    if sampler not in {"sobol", "latin_hypercube"}:
        raise QmcProtocolError(
            "invalid_request", "sampler must be sobol or latin_hypercube"
        )
    samples = _bounded_integer(request["samples"], "samples", 1, MAX_SAMPLES)
    dimensions_limit = MAX_SOBOL_DIMENSIONS if sampler == "sobol" else MAX_DIMENSIONS
    dimensions = _bounded_integer(
        request["dimensions"], "dimensions", 1, dimensions_limit
    )
    if samples * dimensions > MAX_COORDINATES:
        raise QmcProtocolError(
            "invalid_request", "QMC coordinate volume is outside the supported bound"
        )
    seed = request["seed"]
    if seed is not None:
        if (
            not isinstance(seed, str)
            or not seed
            or len(seed) > MAX_SEED_DIGITS
            or not seed.isascii()
            or not seed.isdecimal()
            or (len(seed) > 1 and seed.startswith("0"))
        ):
            raise QmcProtocolError(
                "invalid_request", "seed must be canonical nonnegative decimal"
            )
        seed = _seed_integer(seed)
    scramble = request["scramble"]
    if not isinstance(scramble, bool):
        raise QmcProtocolError("invalid_request", "scramble must be boolean")
    optimization = request["optimization"]
    if optimization not in {None, "random-cd", "lloyd"}:
        raise QmcProtocolError(
            "invalid_request", "optimization must be null, random-cd, or lloyd"
        )
    if sampler == "sobol" and optimization is not None:
        raise QmcProtocolError(
            "invalid_request", "Sobol does not accept Latin-hypercube optimization"
        )
    return {
        "protocol_version": PROTOCOL_VERSION,
        "op": "sample",
        "request_id": request_id,
        "sampler": sampler,
        "samples": samples,
        "dimensions": dimensions,
        "seed": seed,
        "scramble": scramble,
        "optimization": optimization,
    }


def _build_identity() -> str:
    digest = hashlib.sha256(_MODULE.read_bytes()).hexdigest()
    return f"sha256:{digest}"


def _dependency_identity() -> dict[str, str]:
    try:
        scipy_version = importlib.metadata.version("scipy")
        numpy_version = importlib.metadata.version("numpy")
        blake3_version = importlib.metadata.version("blake3")
    except importlib.metadata.PackageNotFoundError as error:
        raise QmcProtocolError(
            "dependency_unavailable", "SciPy, NumPy, and blake3 are required"
        ) from error
    return {
        "python": platform.python_version(),
        "numpy": numpy_version,
        "scipy": scipy_version,
        "blake3": blake3_version,
    }


def _digest_rows(rows: list[list[float]]) -> str:
    try:
        import blake3
    except ImportError as error:
        raise QmcProtocolError(
            "dependency_unavailable", "blake3 is required"
        ) from error
    digest = blake3.blake3()
    for row in rows:
        for coordinate in row:
            digest.update(struct.pack("<d", coordinate))
    return f"blake3:{digest.hexdigest()}"


def _chunk_rows(rows: list[list[float]], request_id: str) -> list[dict[str, Any]]:
    """Split rows and very wide coordinates into bounded ordered subchunks."""
    chunks: list[dict[str, Any]] = []
    dimensions = len(rows[0])
    row_start = 0
    while row_start < len(rows):
        row_count = min(64, len(rows) - row_start)
        while True:
            batch_chunks: list[dict[str, Any]] = []
            dimension_start = 0
            fits = True
            while dimension_start < dimensions:
                width = min(4096, dimensions - dimension_start)
                while True:
                    candidate = [
                        row[dimension_start : dimension_start + width]
                        for row in rows[row_start : row_start + row_count]
                    ]
                    chunk = {
                        "protocol_version": PROTOCOL_VERSION,
                        "op": "rows",
                        "request_id": request_id,
                        "offset": row_start,
                        "count": row_count,
                        "dimension_offset": dimension_start,
                        "width": width,
                        "rows": candidate,
                    }
                    if len(_encode(chunk)) <= MAX_CHUNK_BYTES:
                        batch_chunks.append(chunk)
                        break
                    if width > 1:
                        width = max(1, width // 2)
                        continue
                    fits = False
                    break
                if not fits:
                    break
                dimension_start += width
            if fits:
                chunks.extend(batch_chunks)
                row_start += row_count
                break
            if row_count > 1:
                row_count = max(1, row_count // 2)
                continue
            raise QmcProtocolError(
                "frame_too_large", "one QMC coordinate exceeds the frame bound"
            )
    return chunks


class QmcShim:
    """One-shot SciPy QMC request handler used by the stdio entrypoint."""

    def handle(self, raw_request: dict[str, Any]) -> list[dict[str, Any]]:
        request = validate_request(raw_request)
        try:
            from scipy.stats import qmc
        except ImportError as error:
            raise QmcProtocolError(
                "dependency_unavailable", "SciPy is not installed"
            ) from error

        sampler_name = request["sampler"]
        if sampler_name == "sobol":
            sampler = qmc.Sobol(
                d=request["dimensions"],
                scramble=request["scramble"],
                seed=request["seed"],
            )
            samples = request["samples"]
            if samples > 0 and samples & (samples - 1) == 0:
                rows_array = sampler.random_base2(m=int(math.log2(samples)))
                mode = "random_base2"
            else:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=r"The balance properties of Sobol' points require n to be a power of 2\.",
                        category=UserWarning,
                    )
                    rows_array = sampler.random(n=samples)
                mode = "random"
        else:
            sampler = qmc.LatinHypercube(
                d=request["dimensions"],
                scramble=request["scramble"],
                optimization=request["optimization"],
                seed=request["seed"],
            )
            rows_array = sampler.random(n=request["samples"])
            mode = "random"

        rows = rows_array.tolist()
        if len(rows) != request["samples"] or any(
            len(row) != request["dimensions"]
            or any(
                not math.isfinite(float(value)) or not 0.0 <= float(value) < 1.0
                for value in row
            )
            for row in rows
        ):
            raise QmcProtocolError(
                "invalid_response", "SciPy returned invalid QMC coordinates"
            )
        request_id = request["request_id"]
        responses: list[dict[str, Any]] = [
            {
                "protocol_version": PROTOCOL_VERSION,
                "op": "ready",
                "request_id": request_id,
                "build_identity": _build_identity(),
                "dependencies": _dependency_identity(),
            }
        ]
        responses.extend(_chunk_rows(rows, request_id))
        responses.append(
            {
                "protocol_version": PROTOCOL_VERSION,
                "op": "complete",
                "request_id": request_id,
                "count": len(rows),
                "digest": _digest_rows(rows),
                "mode": mode,
            }
        )
        # Validate the final stream independently of the native decoder.
        for response in responses:
            _encode(response)
        return responses


def _error_response(request_id: str, error: QmcProtocolError) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "op": "error",
        "request_id": request_id,
        "code": error.code,
        "message": error.message[:MAX_ERROR_BYTES],
    }


def main() -> int:
    """Serve one request per process over bounded newline-delimited JSON."""
    for raw_line in sys.stdin.buffer:
        line = raw_line.rstrip(b"\r\n")
        if not line:
            continue
        request_id = ""
        try:
            request = decode_frame(line)
            request_id = (
                request.get("request_id", "") if isinstance(request, dict) else ""
            )
            responses = QmcShim().handle(request)
        except QmcProtocolError as error:
            responses = [_error_response(request_id, error)]
        except Exception as error:  # pragma: no cover - fail closed at process edge
            responses = [
                _error_response(
                    request_id, QmcProtocolError("helper_failure", str(error))
                )
            ]
        for response in responses:
            sys.stdout.buffer.write(_encode(response) + b"\n")
            sys.stdout.buffer.flush()
        break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
