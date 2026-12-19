# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Allow-list validation for ``tools/authoring_differential.py compare``.

Every allow-list entry must carry a non-empty reason. The reason is free text;
the checked-in allow list must stay loadable so ``compare --allow`` reaches the
recordings instead of failing on the list itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools import authoring_differential as tool

ROOT = Path(__file__).resolve().parents[3]
CHECKED_IN = ROOT / "crates/aiperf/tests/authoring-differential"
KEY = "a" * 64


def _recording(path: Path, outcome_text: str) -> Path:
    (path / "outcomes").mkdir(parents=True)
    (path / "outcomes" / "o1.json").write_text(outcome_text, encoding="utf-8")
    record = {"key": KEY, "digest": "o1", "test": "t", "argv": ["aiperf"]}
    (path / "records.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


def _baseline(path: Path, digest: str) -> Path:
    cases = {KEY: {"digest": digest, "test": "t", "argv": ["aiperf"], "outcome": "o0"}}
    path.write_text(json.dumps({"cases": cases, "source": "x"}), encoding="utf-8")
    return path


def _allow(path: Path, entry: dict) -> Path:
    path.write_text(json.dumps({KEY: entry}), encoding="utf-8")
    return path


def test_checked_in_allow_list_is_valid(tmp_path, capsys):
    records = tmp_path / "rec"
    records.mkdir()
    (records / "records.jsonl").write_text("", encoding="utf-8")
    tool.compare(
        CHECKED_IN / "baseline.json",
        records,
        None,
        CHECKED_IN / "allowed.json",
        0,
    )
    assert "invalid allow list" not in capsys.readouterr().err


def test_allowed_change_with_plain_reason_passes(tmp_path):
    records = _recording(tmp_path / "rec", '{"ok": true}')
    new_digest = tool.masked_digest(records, "o1")
    baseline = _baseline(tmp_path / "baseline.json", "0" * 64)
    allow = _allow(
        tmp_path / "allow.json",
        {"digests": [new_digest], "reason": "padded --dispatch is refused"},
    )
    assert tool.compare(baseline, records, None, allow, 0) == 0


@pytest.mark.parametrize("reason", [None, "", "   ", 7])
def test_allow_entry_without_reason_is_rejected(tmp_path, capsys, reason):
    entry = {"digests": ["d"]}
    if reason is not None:
        entry["reason"] = reason
    allow = _allow(tmp_path / "allow.json", entry)
    baseline = _baseline(tmp_path / "baseline.json", "0" * 64)
    # The allow list is rejected before any recording is read.
    missing = tmp_path / "absent"
    assert tool.compare(baseline, missing, None, allow, 0) == 1
    assert "has no non-empty 'reason'" in capsys.readouterr().err
