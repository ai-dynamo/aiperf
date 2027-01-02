#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Analyze the interleaved outside-span A/B/null receipt.

Reads <outdir>/<format>.jsonl produced by tools/graph_outside_span_ab.sh and
prints a compact JSON receipt per format:

  * whole-load `wall_ns` median and 95% bootstrap CI per leg
  * outside-span `outside_ns` median and CI per leg
  * outside-span share (outside / whole load) per leg
  * the adapter's own `load_ns` median per leg
  * the validator facet re-runs' medians per leg
  * the null spread (base_a vs base_b, same binary) and the effect
    (base_a vs head), and the effect as a multiple of the null spread
  * content-digest agreement across every sample of every leg

The verdict is NOT RESOLVABLE when the whole-load effect is not at least twice
the null spread, or when the effect is not a reduction. A format whose effect is
below its own adapter's drift is reported as a null rather than claimed.
"""

import json
import random
import statistics
import sys
from pathlib import Path

LEGS = ("base_a", "head", "base_b")
FACETS = ("detailed", "structure", "timing", "programs")


def bootstrap_ci(values, iters=20000, alpha=0.05, seed=12345):
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    meds = []
    for _ in range(iters):
        meds.append(statistics.median(rng.choices(values, k=n)))
    meds.sort()
    lo = meds[int((alpha / 2) * iters)]
    hi = meds[int((1 - alpha / 2) * iters) - 1]
    return (lo, hi)


def median_ci(values):
    return statistics.median(values), bootstrap_ci(values)


def pct(a, b):
    return (b - a) / a * 100.0


def col(legs, leg, key):
    """One leg's non-null values for `key`; absent keys stay absent."""
    return [s[key] for s in legs[leg] if s.get(key) is not None]


def median_or_none(values):
    """Median, or None when the field was absent (e.g. timing not collected)."""
    return statistics.median(values) if values else None


def _ms(nanoseconds):
    """Nanoseconds to milliseconds, preserving an absent value as absent."""
    return None if nanoseconds is None else nanoseconds / 1e6


def main():
    outdir = Path(sys.argv[1])
    formats = sys.argv[2:]
    if not formats:
        raise SystemExit("usage: graph_outside_span_ab_analyze.py <outdir> <format>...")

    reports = []
    for fmt in formats:
        path = outdir / f"{fmt}.jsonl"
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        legs = {leg: [] for leg in LEGS}
        checksums = set()
        for doc in rows:
            leg = doc["leg"]
            for sample in doc["samples"]:
                legs[leg].append(sample)
            checksums.add(doc["checksum"])

        whole = {leg: col(legs, leg, "wall_ns") for leg in LEGS}
        outside = {leg: col(legs, leg, "outside_ns") for leg in LEGS}
        load = {leg: col(legs, leg, "load_ns") for leg in LEGS}
        facets = {
            leg: {f: col(legs, leg, f"facet_{f}_ns") for f in FACETS} for leg in LEGS
        }

        w_med, w_ci = {}, {}
        o_med, o_ci = {}, {}
        share = {}
        for leg in LEGS:
            w_med[leg], w_ci[leg] = median_ci(whole[leg])
            if outside[leg]:
                o_med[leg], o_ci[leg] = median_ci(outside[leg])
                share[leg] = o_med[leg] / w_med[leg] * 100.0
            else:
                # `outside_ns` is absent when the adapter's span was not
                # recorded, so the share cannot be computed.
                o_med[leg], o_ci[leg], share[leg] = None, None, None

        # Null spread: |base_b - base_a| / base_a on the whole-load median.
        null_effect = abs(pct(w_med["base_a"], w_med["base_b"]))
        head_effect = pct(w_med["base_a"], w_med["head"])  # negative = faster
        multiple = abs(head_effect) / null_effect if null_effect > 0 else float("inf")

        # Outside-span effect (the target metric).
        if o_med["base_a"] is not None and o_med["base_b"] is not None:
            null_outside = abs(pct(o_med["base_a"], o_med["base_b"]))
            head_outside = pct(o_med["base_a"], o_med["head"])
            outside_multiple = (
                abs(head_outside) / null_outside if null_outside > 0 else float("inf")
            )
        else:
            null_outside, head_outside, outside_multiple = None, None, None

        resolvable = multiple >= 2.0 and head_effect < 0
        verdict = "PROVEN" if resolvable else "NOT RESOLVABLE"

        report = {
            "format": fmt,
            "nodes": rows[0]["nodes"],
            "edges": rows[0]["edges"],
            "programs": rows[0]["programs"],
            "roots": rows[0]["roots"],
            "corpus_bytes": rows[0]["corpus_bytes"],
            "corpus_sha256": rows[0]["corpus_sha256"],
            "n_per_leg": len(whole["base_a"]),
            "checksums": sorted(checksums),
            "digest_match": len(checksums) == 1,
            "legs": {
                leg: {
                    "whole_load_ms_median": w_med[leg] / 1e6,
                    "whole_load_ms_ci": [w_ci[leg][0] / 1e6, w_ci[leg][1] / 1e6],
                    "outside_ms_median": _ms(o_med[leg]),
                    "outside_ms_ci": (
                        [_ms(o_ci[leg][0]), _ms(o_ci[leg][1])]
                        if o_ci[leg] is not None
                        else None
                    ),
                    "adapter_load_ms_median": _ms(median_or_none(load[leg])),
                    "outside_share_pct": share[leg],
                    **{
                        f"facet_{facet}_ms_median": _ms(
                            median_or_none(facets[leg][facet])
                        )
                        for facet in FACETS
                    },
                }
                for leg in LEGS
            },
            "null_whole_load_spread_pct": null_effect,
            "head_whole_load_effect_pct": head_effect,
            "effect_multiple_of_null": multiple,
            "null_outside_spread_pct": null_outside,
            "head_outside_effect_pct": head_outside,
            "outside_effect_multiple_of_null": outside_multiple,
            "verdict": verdict,
        }
        reports.append(report)

    print(json.dumps(reports, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
