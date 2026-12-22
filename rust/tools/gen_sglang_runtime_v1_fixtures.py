#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the SGLang runtime.v1 wire fixtures pinned in
``crates/core/tests/grpc_protocols/sglang_protocol.rs``.

The fixtures are ground truth from the upstream proto, not from our DTOs: this
script compiles ``proto/sglang/runtime/v1/sglang.proto`` from an upstream
checkout with ``grpc_tools.protoc`` and serializes the fixture messages with
the generated bindings, so a hand-edited DTO cannot confirm itself.

Usage::

    python tools/gen_sglang_runtime_v1_fixtures.py /path/to/sglang

The checkout's ``proto/sglang/runtime/v1/sglang.proto`` SHA-256 must equal
``aiperf_core::grpc_protocols::sglang::UPSTREAM_PROTO_SHA256``. Fixture bytes were
last captured with libprotoc 36.1 / grpc_tools protobuf 7.36.2.
"""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

EXPECTED_SHA256 = "3e7a78c9d2327530ea22369b2c6159886f720a9887d41a4f2983aebe7f257d2f"
PROTO_REL = Path("proto/sglang/runtime/v1/sglang.proto")


def rust_bytes(data: bytes) -> str:
    parts = []
    for b in data:
        ch = chr(b)
        if ch.isascii() and (ch.isalnum() or ch in " -_.$/"):
            parts.append(f"b'{ch}'")
        else:
            parts.append(f"0x{b:02x}")
    lines, line = [], "    "
    for part in parts:
        if len(line) + len(part) > 88:
            lines.append(line.rstrip())
            line = "    "
        line += part + ", "
    lines.append(line.rstrip())
    return "\n".join(lines)


def show(name: str, msg) -> None:
    data = msg.SerializeToString(deterministic=True)
    print(f"// {name}: {len(data)} bytes")
    print(f"const {name}: &[u8] = &[")
    print(rust_bytes(data))
    print("];")
    print()


def load_bindings(tmp: str):
    # Load the generated module by file path under a private name so an
    # installed `sglang` package can never shadow the generated bindings.
    generated = Path(tmp) / "sglang/runtime/v1/sglang_pb2.py"
    spec = importlib.util.spec_from_file_location("sglang_runtime_v1_pb2", generated)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load generated bindings at {generated}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    checkout = Path(sys.argv[1]).resolve()
    proto = checkout / PROTO_REL
    if not proto.is_file():
        print(f"missing {proto}", file=sys.stderr)
        return 2
    digest = hashlib.sha256(proto.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        print(
            f"{PROTO_REL} digest {digest} != pinned {EXPECTED_SHA256};\n"
            "update the checked-in DTOs and the pin together first",
            file=sys.stderr,
        )
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "grpc_tools.protoc",
                "-I",
                str(checkout / "proto"),
                f"--python_out={tmp}",
                str(proto),
            ],
            check=True,
        )
        pb = load_bindings(tmp)

        from google.protobuf import struct_pb2

        payload = struct_pb2.Struct()
        payload["k"] = "v"
        envelope = pb.KVHintsEnvelope(
            protocol_version="1",
            message_id="msg-1",
            actions=[
                pb.KVHintAction(
                    action_id="act-1",
                    action_type="pin",
                    action_version="2",
                    payload=payload,
                )
            ],
        )

        # Base fixtures (pinned before the upstream-main re-pin).
        show(
            "REQUEST_FIXTURE",
            pb.GenerateRequest(input_ids=[7, 8], stream=True, rid="req-1"),
        )
        show(
            "RESPONSE_FIXTURE",
            pb.GenerateResponse(output_ids=[9, 10], finished=True),
        )
        show(
            "TEXT_REQUEST_FIXTURE",
            pb.TextGenerateRequest(text="hi", stream=True, rid="req-2"),
        )
        show(
            "TEXT_RESPONSE_FIXTURE",
            pb.TextGenerateResponse(text="ok", finished=True),
        )
        show("HEALTH_RESPONSE_FIXTURE", pb.HealthCheckResponse(healthy=True))

        # Extension fixtures added with the upstream-main re-pin.
        show(
            "GENERATE_REQUEST_EXTENSIONS",
            pb.GenerateRequest(
                input_ids=[7, 8],
                stream=True,
                rid="req-1",
                kv_hints=envelope,
                return_text=True,
                image_data=["img"],
                video_data=["vid"],
                audio_data=["aud"],
            ),
        )
        show(
            "TEXT_GENERATE_REQUEST_EXTENSIONS",
            pb.TextGenerateRequest(
                text="hi", stream=True, rid="req-2", kv_hints=envelope
            ),
        )
        show(
            "GENERATE_RESPONSE_EXTENSIONS",
            pb.GenerateResponse(output_ids=[9], finished=True, text="ok"),
        )
        show("KV_HINTS_ENVELOPE", envelope)
    return 0


if __name__ == "__main__":
    sys.exit(main())
