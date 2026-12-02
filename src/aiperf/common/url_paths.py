# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared composition of endpoint URL paths without decoding escaped bytes."""


def join_endpoint_path(base_path: str, sub_path: str) -> str:
    """Append an endpoint unless its full suffix or leading ``v1/`` overlaps.

    Matching complete paths ignore trailing slashes. Otherwise the appended
    path retains its trailing slash. Inputs are paths, not URLs or query strings.
    """
    base_path = base_path.rstrip("/")
    sub_path = sub_path.lstrip("/")
    if not sub_path or base_path.endswith("/" + sub_path.rstrip("/")):
        return base_path
    if base_path.endswith("/v1") and sub_path.startswith("v1/"):
        sub_path = sub_path.removeprefix("v1/")
    return f"{base_path}/{sub_path}"
