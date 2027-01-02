# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decide integration-only tokenizer injection from explicit input/native evidence."""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

import orjson


def _option(args: list[str], name: str, *, short: str | None = None) -> str | None:
    value = None
    for index, arg in enumerate(args):
        if arg.startswith(name + "="):
            value = arg.split("=", 1)[1]
        elif short is not None and arg.startswith(short) and arg != short:
            # Clap accepts both -fpath and -f=path for the native config option.
            value = arg[len(short) :].removeprefix("=")
        elif arg in (name, short) and index + 1 < len(args):
            value = args[index + 1]
    return value


@lru_cache(maxsize=8)
def _endpoint_tokenizers(binary: str, mtime_ns: int, size: int) -> dict[str, bool]:
    # Key by executable freshness, not just a path that a build may replace.
    result = subprocess.run(
        [binary, "--capabilities"], check=True, capture_output=True, timeout=30
    )
    catalog = orjson.loads(result.stdout)
    endpoints: dict[str, bool] = {}
    for name, entry in catalog["endpoint"].items():
        descriptor = entry["metadata"]
        flags = [
            descriptor[key]
            for key in ("tokenizes_input", "produces_tokens", "requires_raw_token_ids")
        ]
        if any(type(flag) is not bool for flag in flags):
            raise ValueError(
                f"Invalid native tokenizer capabilities for endpoint {name}"
            )
        required = any(flags)
        for alias in [name, *descriptor.get("aliases", [])]:
            endpoints[alias.lower().replace("-", "_")] = required
    return endpoints


def needs_tokenizer_default(args: list[str], binary: str) -> bool:
    """Never override explicit/config-owned choices or infer support from missing metadata."""
    if (
        _option(args, "--tokenizer") is not None
        or _option(args, "--config", short="-f") is not None
    ):
        return False
    if any(
        _option(args, flag) is not None
        for flag in (
            "--synthetic-input-tokens-mean",
            "--synthetic-input-tokens-stddev",
            "--prompt-input-tokens-mean",
            "--prompt-input-tokens-stddev",
            "--isl",
            "--isl-stddev",
            "--isl-osl-pairs",
            "--isl-min",
            "--isl-max",
            "--isl-steps",
        )
    ):
        return True
    # default_endpoint_type in canonical_options/endpoint.rs owns the CLI default.
    endpoint = (_option(args, "--endpoint-type") or "chat").lower().replace("-", "_")
    stat = Path(binary).stat()
    capabilities = _endpoint_tokenizers(binary, stat.st_mtime_ns, stat.st_size)
    # Unknown/auto endpoints must reach native validation/detection unchanged.
    return capabilities.get(endpoint, False)
