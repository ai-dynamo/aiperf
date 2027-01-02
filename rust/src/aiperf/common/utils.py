# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
from collections.abc import Callable
from typing import Any

import orjson

from aiperf.common import aiperf_logger
from aiperf.common.aiperf_logger import AIPerfLogger

_logger = AIPerfLogger(__name__)


def load_json_str(
    json_str: str | bytes, func: Callable = lambda x: x
) -> dict[str, Any]:
    """
    Deserializes JSON encoded string or bytes into Python object.

    Args:
      - json_str: string or bytes
          JSON encoded string or bytes
      - func: callable
          A function that takes deserialized JSON object. This can be used to
          run validation checks on the object. Defaults to identity function.
    """
    try:
        # Note: orjson may not parse JSON the same way as Python's standard json library,
        # notably being stricter on UTF-8 conformance.
        # Refer to https://github.com/ijl/orjson?tab=readme-ov-file#str for details.
        return func(orjson.loads(json_str))
    except orjson.JSONDecodeError as e:
        raw = (
            json_str[:200]
            if isinstance(json_str, str)
            else json_str[:200].decode("utf-8", errors="replace")
        )
        snippet = raw + ("..." if len(json_str) > 200 else "")
        _logger.warning(f"Failed to parse JSON string: '{snippet}' - {e!r}")
        raise


# Attribute helper diagnostics to their caller rather than this module.
# NOTE: Using similar logic to logging._srcfile.
_srcfile = os.path.normcase(__file__)
aiperf_logger._ignored_files.append(_srcfile)
