# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dashboard's sweep presentation must stay the operator's own code.

The local sweep page is meant to present the *exact* operator sweep view, so
its presentation logic is ported rather than reimplemented:

- the CLI dashboard's ``sweep-detail-pure.js`` asset is the operator's
  ``aiperf:sweep-detail-pure`` block, sliced between its sentinels.
- the CLI dashboard's ``sweep-detail-helpers.js`` asset is the
  operator's ``pages/sweep-detail-helpers.js``.

Both are byte-identical to their originals apart from a file header, so the
operator's own presentation tests stay satisfiable against them, and a
behavioural difference between the two pages is impossible by construction.

That property is only worth anything while it holds, and it is exactly the kind
of thing that erodes silently: someone fixes a bug in one copy and not the
other, and the two pages quietly diverge. These tests are the tripwire. They
compare the copies themselves rather than re-asserting behaviour the operator
suite already covers.

Deliberately NOT asserted here: the operator's pure block may only be edited in
the operator's file (the dashboard copy is generated from it). If a genuine
dashboard-only difference is ever needed, it belongs in
``pages/sweep-projection.js`` - the adapter - not in a forked helper.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DIR = REPO_ROOT / "crates/kube/assets/operator-ui/pages"
DASHBOARD_DIR = REPO_ROOT / "crates/aiperf/assets/dashboard/pages"

OPERATOR_DETAIL = OPERATOR_DIR / "sweep-detail.js"
OPERATOR_HELPERS = OPERATOR_DIR / "sweep-detail-helpers.js"
PORTED_PURE = DASHBOARD_DIR / "sweep-detail-pure.js"
PORTED_HELPERS = DASHBOARD_DIR / "sweep-detail-helpers.js"

PURE_BEGIN = "// aiperf:sweep-detail-pure:begin"
PURE_END = "// aiperf:sweep-detail-pure:end"


def _operator_pure_block() -> str:
    """The operator's pure block, sliced by its own sentinel comments."""
    lines = OPERATOR_DETAIL.read_text(encoding="utf-8").split("\n")
    start = next(i for i, line in enumerate(lines) if line.strip() == PURE_BEGIN)
    end = next(i for i, line in enumerate(lines) if line.strip() == PURE_END)
    return "\n".join(lines[start : end + 1]).rstrip("\n")


def _ported_pure_block() -> str:
    """The dashboard copy's block, from its first sentinel to the end."""
    lines = PORTED_PURE.read_text(encoding="utf-8").split("\n")
    start = next(i for i, line in enumerate(lines) if line.strip() == PURE_BEGIN)
    return "\n".join(lines[start:]).rstrip("\n")


def _strip_module_noise(text: str) -> list[str]:
    """Drop imports, comments and blank lines, keeping code lines verbatim."""
    kept = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("import "):
            continue
        if (
            stripped.startswith("//")
            or stripped.startswith("*")
            or stripped.startswith("/*")
        ):
            continue
        kept.append(line)
    return kept


def test_the_ported_pure_block_is_the_operators_block() -> None:
    """The dashboard's pure block is the operator's, sentinel to sentinel."""
    assert _ported_pure_block() == _operator_pure_block(), (
        "crates/aiperf/assets/dashboard/pages/sweep-detail-pure.js has drifted from the "
        "operator's aiperf:sweep-detail-pure block in "
        "crates/kube/assets/operator-ui/pages/sweep-detail.js. Re-slice it from the operator "
        "file rather than editing the copy: a dashboard-only difference belongs in "
        "pages/sweep-projection.js."
    )


def test_the_ported_pure_block_still_declares_its_sentinels() -> None:
    """The slice markers survive, so the block stays machine-extractable."""
    text = PORTED_PURE.read_text(encoding="utf-8")
    assert PURE_BEGIN in text, "the ported block lost its begin sentinel"
    assert PURE_END in text, "the ported block lost its end sentinel"


def test_the_ported_helpers_are_the_operators_helpers() -> None:
    """The dashboard's helpers are the operator's, line for line."""
    operator = _strip_module_noise(OPERATOR_HELPERS.read_text(encoding="utf-8"))
    ported = _strip_module_noise(PORTED_HELPERS.read_text(encoding="utf-8"))
    assert ported == operator, (
        "crates/aiperf/assets/dashboard/pages/sweep-detail-helpers.js has drifted from "
        "crates/kube/assets/operator-ui/pages/sweep-detail-helpers.js. The port is meant to be "
        "verbatim; put dashboard-only logic in pages/sweep-projection.js."
    )


@pytest.mark.parametrize(
    "name",
    [
        "activeVariation",
        "currentCellCaption",
        "sweepPresentationModel",
        "isBoundedVariationCount",
        "variationsCardModel",
        "kpiVariationAttribution",
        "slaFilterMetricKey",
        "formatSlaFilter",
        "slaClaimState",
        "kpiSlaAnnotation",
        "nonSuccessCardModel",
        "sweepSourceTitle",
    ],
)
def test_every_pure_helper_is_exported_for_the_page(name: str) -> None:
    """The page composes these, so each must be reachable as an export."""
    text = PORTED_PURE.read_text(encoding="utf-8")
    assert re.search(rf"^export function {name}\(", text, re.M), (
        f"{name} is not exported from the ported pure block, so the sweep page "
        f"cannot call it"
    )


def test_the_page_uses_the_shared_current_caption_helper() -> None:
    """The public in-flight projection feeds the child-phase-aware helper."""
    page = (DASHBOARD_DIR / "sweep-detail.js").read_text(encoding="utf-8")
    projection = (DASHBOARD_DIR / "sweep-projection.js").read_text(encoding="utf-8")

    assert "currentCellCaption," in page
    assert "currentCell: inFlight.currentCell" in page
    assert "childPhase: inFlight.currentCell?.phase" in page
    assert "phaseMode," in page
    assert "phase: trialPhaseLabel(t)" in projection


def _projection_captions(source: str) -> dict[str, str]:
    """Execute the real projection and shared caption as one production path."""
    from tests.ui.node_utils import run_node

    projection = re.sub(r"^import .*$", "", source, flags=re.MULTILINE)
    projection = re.sub(r"^export ", "", projection, flags=re.MULTILINE)
    script = (
        projection
        + "\n"
        + _operator_pure_block()
        + r"""
function currentFor(state) {
  return inFlightTrials({
    cells: {}, trials: { t: { cell_index: 4, trial: 0, state } },
  }).currentCell;
}
function caption(currentCell) {
  return currentCellCaption({
    currentCell, childPhase: currentCell?.phase, phaseMode: 'live', valuesLabel: null,
  });
}
const admitted = currentFor('admitted');
const executing = currentFor('executing');
const missing = currentFor('executing');
delete missing.phase;
console.log(JSON.stringify({
  admitted: caption(admitted),
  executing: caption(executing),
  missing: caption(missing),
}));
"""
    )
    return json.loads(run_node(script))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not found on PATH")
def test_projection_phase_drives_starting_running_and_current_captions() -> None:
    """Deleting the phase feed must change the first two results (see below)."""
    source = (DASHBOARD_DIR / "sweep-projection.js").read_text(encoding="utf-8")

    assert _projection_captions(source) == {
        "admitted": "starting variation 4 · trial 0",
        "executing": "running variation 4 · trial 0",
        "missing": "current variation 4 · trial 0",
    }


@pytest.mark.skipif(shutil.which("node") is None, reason="node not found on PATH")
def test_projection_caption_tripwire_detects_a_deleted_phase_feed() -> None:
    """Known-failing control: the behavioral assertions cannot pass by accident."""
    source = (DASHBOARD_DIR / "sweep-projection.js").read_text(encoding="utf-8")
    broken = source.replace("      phase: trialPhaseLabel(t),\n", "")
    assert broken != source

    assert _projection_captions(broken) == {
        "admitted": "current variation 4 · trial 0",
        "executing": "current variation 4 · trial 0",
        "missing": "current variation 4 · trial 0",
    }


def test_the_page_reads_the_projection_and_never_the_rest_routes() -> None:
    """The sweep page is a projection client, not a REST client.

    The operator page fetches Kubernetes REST; the local page must not. This
    pins that the local page's data source is the projection, not REST.
    """
    page = (DASHBOARD_DIR / "sweep-detail.js").read_text(encoding="utf-8")
    for forbidden in ("fetch(", "api.getSweep", "XMLHttpRequest", "/api/v1/"):
        assert forbidden not in page, (
            f"the sweep page reaches for {forbidden!r}; it must render the "
            f"projection the WebSocket installs, not fetch a REST surface"
        )
