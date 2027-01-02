#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the native vLLM protobuf source contract owned by core::grpc_protocols.

The default and ``--sources-only`` checks are dependency-free. They verify the
complete vendored files and provenance manifest, not a generated descriptor.
``build.rs`` generates bindings and the descriptor using the pinned Rust protox
compiler; the crate's ``vllm_protocol`` test verifies its complete descriptor hash.
No checked-in descriptor or handwritten vLLM DTO exists, and this tool never
invokes Cargo or protoc.

Usage::

    python tools/check_vllm_descriptor.py
    python tools/check_vllm_descriptor.py --sources-only
    python tools/check_vllm_descriptor.py --descriptor /path/to/vllm_descriptor.bin
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tomllib
from pathlib import Path
from typing import Any

SCHEMA_DIRECTORY = Path("crates/core/proto/vllm")
PIN_MANIFEST = SCHEMA_DIRECTORY / "upstream.toml"
PINNED_REPOSITORY = "https://github.com/vllm-project/vllm"
PINNED_REVISION = "e30bf70c5dfb90fd9b31a8f4692b49df9b223704"
PINNED_DESCRIPTOR_SHA256 = (
    "43c883fc578367362b3850c748aeda23adb10f33c972a2c0a3486d12e0d2ee4a"
)
# Keep these reviewed pins aligned with the owning crate's descriptor_provenance test.
_SCHEMA_HASHES = {
    "control.proto": "219297a28bc59092f7eeb89be2e1e423f6efc6a837ed6d8159afaa17a04604d8",
    "inference.proto": "8ccf86bcaa66588008716a43f7eeb073fdf07cb9c77f8b0c41e502ddb8b339c1",
}
_SCHEMA_SOURCES = {
    name: f"https://raw.githubusercontent.com/vllm-project/vllm/{PINNED_REVISION}/rust/proto/{name}"
    for name in _SCHEMA_HASHES
}


class DescriptorVerificationError(RuntimeError):
    """Pinned-source or descriptor verification failed."""


def _expect_string(table: dict[str, Any], key: str, context: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value:
        raise DescriptorVerificationError(
            f"{PIN_MANIFEST}: {context}.{key} must be a non-empty string"
        )
    return value


def _load_pin_manifest(repository_root: Path) -> dict[str, str]:
    manifest_path = repository_root / PIN_MANIFEST
    try:
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        raise DescriptorVerificationError(
            f"invalid or missing pinned source manifest {manifest_path}: {error}"
        ) from error

    for key, expected in (
        ("repository", PINNED_REPOSITORY),
        ("revision", PINNED_REVISION),
        ("descriptor_sha256", PINNED_DESCRIPTOR_SHA256),
    ):
        if manifest.get(key) != expected:
            raise DescriptorVerificationError(
                f"{PIN_MANIFEST}: {key} must be the reviewed pin {expected!r}"
            )

    schemas = manifest.get("schema")
    if not isinstance(schemas, list) or not all(
        isinstance(schema, dict) for schema in schemas
    ):
        raise DescriptorVerificationError(
            f"{PIN_MANIFEST}: schema must be an array of tables"
        )

    pinned_hashes: dict[str, str] = {}
    for index, schema in enumerate(schemas):
        context = f"schema[{index}]"
        path = _expect_string(schema, "path", context)
        source = _expect_string(schema, "source", context)
        sha256 = _expect_string(schema, "sha256", context)
        if path not in _SCHEMA_SOURCES:
            raise DescriptorVerificationError(
                f"{PIN_MANIFEST}: {context}.path is not a pinned schema: {path!r}"
            )
        if path in pinned_hashes:
            raise DescriptorVerificationError(
                f"{PIN_MANIFEST}: duplicate pinned schema path: {path!r}"
            )
        if source != _SCHEMA_SOURCES[path]:
            raise DescriptorVerificationError(
                f"{PIN_MANIFEST}: {context}.source must be {_SCHEMA_SOURCES[path]!r}"
            )
        if sha256 != _SCHEMA_HASHES[path]:
            raise DescriptorVerificationError(
                f"{PIN_MANIFEST}: {context}.sha256 must be the reviewed pin "
                f"{_SCHEMA_HASHES[path]}"
            )
        pinned_hashes[path] = sha256

    if pinned_hashes.keys() != _SCHEMA_SOURCES.keys():
        missing = sorted(_SCHEMA_SOURCES.keys() - pinned_hashes.keys())
        raise DescriptorVerificationError(
            f"{PIN_MANIFEST}: missing pinned schemas: {', '.join(missing)}"
        )
    return pinned_hashes


def validate_pinned_sources(repository_root: Path) -> None:
    """Verify complete native vLLM source bytes against independently reviewed pins."""

    for path, expected_sha256 in _load_pin_manifest(repository_root).items():
        source_path = repository_root / SCHEMA_DIRECTORY / path
        try:
            contents = source_path.read_bytes()
        except OSError as error:
            raise DescriptorVerificationError(
                f"required schema source is missing or unreadable: {source_path}: {error}"
            ) from error
        actual_sha256 = hashlib.sha256(contents).hexdigest()
        if actual_sha256 != expected_sha256:
            raise DescriptorVerificationError(
                f"{source_path}: schema does not match pinned upstream sha256 "
                f"{expected_sha256} (actual {actual_sha256})"
            )


def source_integrity_violation(repository_root: Path) -> str | None:
    """Return a source-only policy error without compiling anything."""

    try:
        validate_pinned_sources(repository_root)
    except DescriptorVerificationError as error:
        return str(error)
    return None


def validate_descriptor(descriptor: Path) -> None:
    """Verify an explicitly supplied protox output against the reviewed full-set pin."""

    try:
        contents = descriptor.read_bytes()
    except OSError as error:
        raise DescriptorVerificationError(
            f"descriptor is missing or unreadable: {descriptor}: {error}"
        ) from error
    actual_sha256 = hashlib.sha256(contents).hexdigest()
    if actual_sha256 != PINNED_DESCRIPTOR_SHA256:
        raise DescriptorVerificationError(
            f"{descriptor}: descriptor does not match pinned sha256 "
            f"{PINNED_DESCRIPTOR_SHA256} (actual {actual_sha256}); "
            "use the owning crate's pinned protox build output"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root (default: repository containing this tool)",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--sources-only",
        action="store_true",
        help="verify pinned source integrity (also the default); no compiler required",
    )
    action.add_argument(
        "--descriptor",
        type=Path,
        help="also verify this existing protox-generated descriptor (no build is run)",
    )
    arguments = parser.parse_args(argv)
    try:
        validate_pinned_sources(arguments.repository_root.resolve())
        if arguments.descriptor is not None:
            validate_descriptor(arguments.descriptor)
    except DescriptorVerificationError as error:
        print(f"check-vllm-descriptor: {error}", file=sys.stderr)
        return 1
    if arguments.descriptor is not None:
        print(
            f"{PIN_MANIFEST} matches the pinned vLLM sources; "
            f"{arguments.descriptor} matches the pinned complete descriptor "
            f"(sha256={PINNED_DESCRIPTOR_SHA256})"
        )
    else:
        print(
            f"{PIN_MANIFEST} matches the pinned vLLM sources; "
            "generated descriptor not checked (use --descriptor or run the "
            "aiperf-core grpc_protocols vllm_protocol test)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
