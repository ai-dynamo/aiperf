# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared composition of endpoint URL paths without decoding escaped bytes."""


def join_endpoint_path(
    base_path: str, sub_path: str, *, allow_trailing_slash_overlap: bool = False
) -> str:
    """Append an endpoint unless its full suffix or leading ``v1/`` overlaps.

    Decision callers can ignore trailing slashes in overlap detection while
    retaining the authored complete path. Other callers match the exact suffix.
    Inputs are paths, not URLs or query strings.
    """
    normalized_base = base_path.rstrip("/")
    sub_path = sub_path.lstrip("/")
    if normalized_base.endswith("/v1") and sub_path == "v1/":
        return normalized_base + "/"
    suffix = sub_path.rstrip("/") if allow_trailing_slash_overlap else sub_path
    if not sub_path or normalized_base.endswith("/" + suffix):
        return base_path
    if normalized_base.endswith("/v1") and sub_path.startswith("v1/"):
        sub_path = sub_path.removeprefix("v1/")
    return f"{normalized_base}/{sub_path}"
