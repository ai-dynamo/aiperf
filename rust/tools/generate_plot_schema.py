#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate/check the plot-owned external manifest schema, without handler imports."""

from __future__ import annotations

import argparse
from pathlib import Path

import orjson

from aiperf.plot.schema.schemas import PluginsManifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = (
        Path(__file__).resolve().parents[1]
        / "src/aiperf/plot/schema/plugins.schema.json"
    )
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "plugins.schema.json",
        **PluginsManifest.model_json_schema(),
    }
    content = orjson.dumps(schema, option=orjson.OPT_INDENT_2) + b"\n"
    if args.check:
        if path.read_bytes() != content:
            print(f"{path} is out of date; run tools/generate_plot_schema.py")
            return 1
    else:
        path.write_bytes(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
