# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate with an isolated uv environment containing scipy==1.18.1.

Run its Python with -I and pass the output JSON path as the only argument.
The AIPerf Python oracle at da03753e8204471d88478e760821ea9bc168e235
uses scipy.stats.ks_2samp with its default two-sided/auto options.
"""

import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import ks_2samp, kstwo, t

assert scipy.__version__ == "1.18.1", scipy.__version__


def recipe(n, shift=0.0, bins=0):
    return {"n": n, "shift": shift, "bins": bins}


def sample(spec):
    if isinstance(spec, list):
        return np.array(spec, dtype=float)
    values = np.arange(spec["n"], dtype=float) / spec["n"] + spec["shift"]
    return np.floor(values * spec["bins"]) if spec["bins"] else values


cases = [
    ("identical_ties", [0, 0, 1, 1], [0, 0, 1, 1]),
    ("exact_failure_fallback", list(range(7)), [i + 0.5 for i in range(7)]),
    ("unequal_ties", [0, 0, 0, 1, 2, 2, 3], [0, 1, 1, 2, 2]),
    ("separated_small", [0] * 8, [1] * 8),
    ("unequal_small_tail", [0] * 80, [1] * 90),
    ("product_cutoff_below", recipe(1000), recipe(1000, 0.06)),
    ("product_cutoff_above", recipe(1001), recipe(1000, 0.06)),
    ("near_threshold_high", recipe(1200), recipe(1200, 0.054)),
    ("near_threshold_low", recipe(1200), recipe(1200, 0.057)),
    ("large_ties", recipe(1500, bins=10), recipe(1700, 0.03, 10)),
    ("auto_exact_10000", recipe(10000), recipe(10000, 0.019)),
    ("auto_asymp_10001", recipe(10001), recipe(10001, 0.019)),
    ("auto_max_not_product", recipe(10001), recipe(2, 0.2)),
    ("asymp_unequal", recipe(12000), recipe(173, 0.08)),
    ("asymp_separated", recipe(10001), recipe(10001, 2.0)),
]
rows = []
for name, a, b in cases:
    values = {"name": name, "prior": a, "latest": b, "methods": {}}
    for method in ["auto", "exact", "asymp"]:
        with warnings.catch_warnings(record=True) as caught:
            result = ks_2samp(sample(a), sample(b), method=method)
        values["methods"][method] = {
            "distance": float(result.statistic),
            "p_value": float(result.pvalue),
            "warnings": [str(w.message) for w in caught],
        }
    rows.append(values)

sf = [
    {"n": n, "distance": d, "p_value": float(kstwo.sf(d, n))}
    for n, d in [
        (2, 0.3),
        (2, 0.5),
        (2, 0.8),
        (10, 0.04),
        (10, 0.08),
        (50, 0.1),
        (50, 0.2),
        (140, 0.06),
        (140, 0.15),
        (141, 0.06),
        (141, 0.12),
        (141, 0.13),
        (5000, 0.01),
        (5000, 0.019),
        (5000, 0.02),
        (5000, 0.021),
        (5000, 0.03),
        (5000, 0.1),
        (100000, 0.003),
        (100001, 0.003),
    ]
]
criticals = [
    {
        "df": df,
        "confidence": confidence,
        "value": float(t.ppf((1 + confidence) / 2, df)),
    }
    for df in [1, 9, 10, 30, 100]
    for confidence in [0.90, 0.92, 0.95, 0.99]
]
output = {
    "oracle": {
        "python": platform.python_version(),
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "python_source_revision": "da03753e8204471d88478e760821ea9bc168e235",
    },
    "ks": rows,
    "kstwo_sf": sf,
    "student_t": criticals,
}
Path(sys.argv[1]).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
