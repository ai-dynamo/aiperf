# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coverage for the FFmpeg source and attribution contract."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_ffmpeg_source_and_attribution_lock_the_security_release() -> None:
    """The shipped source archive, checksum and attribution lock FFmpeg 8.1.2."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    attributions = (ROOT / "ATTRIBUTIONS-container.md").read_text(encoding="utf-8")

    version_match = re.search(r"^ARG FFMPEG_VERSION=(\S+)$", dockerfile, re.MULTILINE)
    assert version_match is not None
    version = version_match.group(1)
    assert version == "8.1.2"
    assert f"- **Version**: {version}" in attributions
    assert f"ffmpeg-{version}.tar.xz" in attributions

    sha256_match = re.search(r"^ARG FFMPEG_SHA256=(\S+)$", dockerfile, re.MULTILINE)
    assert sha256_match is not None
    assert re.fullmatch(r"[0-9a-f]{64}", sha256_match.group(1)) is not None
    assert (
        'echo "${FFMPEG_SHA256}  ffmpeg-${FFMPEG_VERSION}.tar.xz" | sha256sum -c -'
        in dockerfile
    )
