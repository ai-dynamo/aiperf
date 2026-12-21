# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Additional edge-case tests for operator UI format helpers."""

from __future__ import annotations

import json
from pathlib import Path

from tests.ui.node_utils import localized_number, run_node

FORMAT_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "aiperf"
    / "operator"
    / "ui"
    / "lib"
    / "format.js"
)


def _format_cases() -> dict[str, str | None]:
    script = f"""
        import {{
          fmtBytes,
          fmtInt,
          fmtNumber,
          fmtPercent,
          fmtPrecise,
          fmtThroughput,
        }} from {FORMAT_PATH.as_uri()!r};

        const cases = {{
          numberNullDefault: fmtNumber(null),
          numberUndefinedDefault: fmtNumber(undefined),
          numberCustomFallback: fmtNumber(null, 2, 'n/a'),
          numberNaN: fmtNumber(Number.NaN),
          numberInfinity: fmtNumber(Number.POSITIVE_INFINITY),
          numberNegativeInfinity: fmtNumber(Number.NEGATIVE_INFINITY),
          numberVerySmallPositive: fmtNumber(0.0001234, 2),
          numberVerySmallNegative: fmtNumber(-0.0001234, 2),
          numberSubOne: fmtNumber(0.12345, 2),
          numberLarge: fmtNumber(1234567890.125, 2),
          expectedNumberLarge: new Intl.NumberFormat(undefined, {{
            minimumFractionDigits: 2, maximumFractionDigits: 2
          }}).format(1234567890.125),
          numberNegative: fmtNumber(-1234.56, 1),

          intNullDefault: fmtInt(null),
          intUndefinedDefault: fmtInt(undefined),
          intCustomFallback: fmtInt(null, 'n/a'),
          intNaN: fmtInt(Number.NaN),
          intInfinity: fmtInt(Number.POSITIVE_INFINITY),
          intRoundedPositive: fmtInt(1234.5),
          intRoundedNegative: fmtInt(-1234.5),

          throughputNull: fmtThroughput(null),
          throughputUndefined: fmtThroughput(undefined),
          throughputNaN: fmtThroughput(Number.NaN),
          throughputInfinity: fmtThroughput(Number.POSITIVE_INFINITY),
          throughputSmall: fmtThroughput(0.004),
          throughputLarge: fmtThroughput(1234567.89),
          expectedThroughputLarge: new Intl.NumberFormat(undefined, {{
            minimumFractionDigits: 2, maximumFractionDigits: 2
          }}).format(1234567.89),
          throughputNegative: fmtThroughput(-12.34),

          bytesNull: fmtBytes(null),
          bytesUndefined: fmtBytes(undefined),
          bytesNaN: fmtBytes(Number.NaN),
          bytesInfinity: fmtBytes(Number.POSITIVE_INFINITY),
          bytesNegative: fmtBytes(-1),
          bytesZero: fmtBytes(0),
          bytesOne: fmtBytes(1),
          bytesJustBelowKib: fmtBytes(1023),
          bytesOneKib: fmtBytes(1024),
          bytesJustBelowMib: fmtBytes(1024 * 1024 - 1),
          bytesOneMib: fmtBytes(1024 * 1024),
          bytesLarge: fmtBytes(5 * 1024 * 1024),

          preciseNullDefault: fmtPrecise(null),
          preciseCustomFallback: fmtPrecise(null, 'n/a'),
          percentNull: fmtPercent(null),
          percentNaN: fmtPercent(Number.NaN),
          percentTiny: fmtPercent(0.004, 1),
        }};
        console.log(JSON.stringify(cases));
    """
    return json.loads(run_node(script))


def test_null_and_undefined_values_use_declared_fallbacks() -> None:
    cases = _format_cases()

    assert cases["numberNullDefault"] == "---"
    assert cases["numberUndefinedDefault"] == "---"
    assert cases["numberCustomFallback"] == "n/a"
    assert cases["intNullDefault"] == "---"
    assert cases["intUndefinedDefault"] == "---"
    assert cases["intCustomFallback"] == "n/a"
    assert cases["throughputNull"] == "---"
    assert cases["throughputUndefined"] == "---"
    assert cases["bytesNull"] == "---"
    assert cases["bytesUndefined"] == "---"
    assert cases["preciseNullDefault"] == "—"
    assert cases["preciseCustomFallback"] == "n/a"
    assert cases["percentNull"] == "---"


def test_non_finite_values_use_display_fallbacks_not_raw_nan_or_infinity() -> None:
    cases = _format_cases()

    assert cases["numberNaN"] == "---"
    assert cases["numberInfinity"] == "---"
    assert cases["numberNegativeInfinity"] == "---"
    assert cases["intNaN"] == "---"
    assert cases["intInfinity"] == "---"
    assert cases["throughputNaN"] == "---"
    assert cases["throughputInfinity"] == "---"
    assert cases["bytesNaN"] == "---"
    assert cases["bytesInfinity"] == "---"
    assert cases["percentNaN"] == "---"


def test_number_formatting_keeps_tiny_values_visible_and_large_values_grouped() -> None:
    cases = _format_cases()

    assert cases["numberVerySmallPositive"] == localized_number(0.00012, 5)
    assert cases["numberVerySmallNegative"] == localized_number(-0.00012, 5)
    assert cases["numberSubOne"] == localized_number(0.1235, 4)
    assert cases["numberLarge"] == cases["expectedNumberLarge"]
    assert cases["numberNegative"] == localized_number(-1234.6, 1)


def test_integer_formatting_rounds_and_groups_positive_and_negative_values() -> None:
    cases = _format_cases()

    assert cases["intRoundedPositive"] == localized_number(1235, 0)
    assert cases["intRoundedNegative"] == localized_number(-1234, 0)


def test_throughput_formatting_handles_small_large_and_negative_values() -> None:
    cases = _format_cases()

    # Rates are pinned to two decimals across the console. The one exception is
    # a value that two decimals would render as "0.00": "0.004", not "0.00400"
    # -- the widening exists to keep a tiny value visible, not to invent
    # precision, and trailing zeros after a decimal point read as significant.
    assert cases["throughputSmall"] == localized_number(0.004, 3)
    assert cases["throughputLarge"] == cases["expectedThroughputLarge"]
    assert cases["throughputNegative"] == localized_number(-12.34, 2)


def test_byte_formatting_covers_boundaries_and_rejects_negative_sizes() -> None:
    cases = _format_cases()

    assert cases["bytesNegative"] == "---"
    assert cases["bytesZero"] == f"{localized_number(0, 0)} B"
    assert cases["bytesOne"] == f"{localized_number(1, 0)} B"
    assert cases["bytesJustBelowKib"] == f"{localized_number(1023, 0)} B"
    assert cases["bytesOneKib"] == f"{localized_number(1.0, 1)} KiB"
    assert cases["bytesJustBelowMib"] == f"{localized_number(1024.0, 1)} KiB"
    assert cases["bytesOneMib"] == f"{localized_number(1.0, 1)} MiB"
    assert cases["bytesLarge"] == f"{localized_number(5.0, 1)} MiB"


def test_percent_formatting_keeps_tiny_percentages_visible() -> None:
    cases = _format_cases()

    # Same contract as throughputSmall: stay visible, do not fabricate digits.
    assert cases["percentTiny"] == f"{localized_number(0.004, 3)}%"
