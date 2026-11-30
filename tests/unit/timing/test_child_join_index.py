# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ChildJoinIndex keeps an exact per-parent count under every mutation it overrides."""

import random
from collections import Counter

import pytest
from pytest import param

from aiperf.timing.branch_orchestrator import (
    ChildJoinEntry,
    ChildJoinIndex,
    any_child_tracked_for_parent,
)

PARENTS = ["p0", "p1", "p2", "p3"]


def _entries(*parents: str) -> list[ChildJoinEntry]:
    return [
        ChildJoinEntry(parent_correlation_id=p, gated_turn_index=i, prereq_key=None)
        for i, p in enumerate(parents)
    ]


def _expected_counts(index: ChildJoinIndex) -> dict[str, int]:
    """Tracked children per parent, recomputed from the stored entries."""
    counts: Counter[str] = Counter()
    for entries in dict(index).values():
        counts.update({e.parent_correlation_id for e in entries})
    return dict(counts)


def _assert_consistent(index: ChildJoinIndex) -> None:
    # Exact equality: no stale parents, no zero counts, no double counts.
    assert index.tracked_per_parent == _expected_counts(index)
    snapshot = dict(index)
    for parent in [*PARENTS, "never"]:
        assert any_child_tracked_for_parent(
            index, parent
        ) == any_child_tracked_for_parent(snapshot, parent)


def test_counts_stay_exact_under_random_churn() -> None:
    rng = random.Random(7)
    index = ChildJoinIndex()
    plain: dict[str, list[ChildJoinEntry]] = {}
    for _ in range(3000):
        # A small key pool makes replacing an already-tracked child common.
        child = f"c{rng.randrange(12)}"
        op = rng.random()
        if op < 0.45:
            # 0-3 entries: empty, one parent, the same parent twice
            # (multi-gate), or several parents.
            entries = _entries(*rng.choices(PARENTS, k=rng.randrange(4)))
            index[child] = entries
            plain[child] = entries
        elif op < 0.75:
            assert index.pop(child, None) == plain.pop(child, None)
        elif op < 0.95:
            if child in plain:
                del index[child]
                del plain[child]
        elif op < 0.96:
            index.clear()
            plain.clear()
        assert dict(index) == plain
        _assert_consistent(index)


@pytest.mark.parametrize(
    "first, second",
    [
        param(("p0",), ("p1",), id="replace-with-other-parent"),
        param(("p0",), ("p0",), id="replace-with-same-parent"),
        param(("p0", "p1"), ("p1",), id="replace-multi-parent-with-subset"),
        param(("p0", "p0"), (), id="replace-multi-gate-with-empty"),
    ],
)  # fmt: skip
def test_replacing_a_tracked_child_moves_its_count(
    first: tuple[str, ...], second: tuple[str, ...]
) -> None:
    index = ChildJoinIndex()
    index["c"] = _entries(*first)
    index["c"] = _entries(*second)
    assert index.tracked_per_parent == dict.fromkeys(set(second), 1)


@pytest.mark.parametrize(
    "remove",
    [
        param(lambda index: index.pop("c"), id="pop"),
        param(lambda index: index.pop("c", None), id="pop-default"),
        param(lambda index: index.__delitem__("c"), id="del"),
        param(lambda index: index.clear(), id="clear"),
    ],
)  # fmt: skip
def test_removing_the_last_child_drops_the_parent(remove) -> None:
    index = ChildJoinIndex()
    index["other"] = _entries("p1")
    index["c"] = _entries("p0", "p0", "p1")
    remove(index)
    _assert_consistent(index)
    assert not any_child_tracked_for_parent(index, "p0")


def test_missing_keys_leave_counts_unchanged() -> None:
    index = ChildJoinIndex()
    index["c"] = _entries("p0")
    assert index.pop("missing", None) is None
    with pytest.raises(KeyError):
        index.pop("missing")
    with pytest.raises(KeyError):
        del index["missing"]
    assert index.tracked_per_parent == {"p0": 1}


@pytest.mark.parametrize(
    "mutate",
    [
        param(lambda index: index.setdefault("c", _entries("p0")), id="setdefault"),
        param(lambda index: index.update({"c": _entries("p0")}), id="update"),
        param(lambda index: index.popitem(), id="popitem"),
        param(lambda index: index.__ior__({"c": _entries("p0")}), id="ior"),
    ],
)  # fmt: skip
def test_mutators_that_would_bypass_the_count_raise(mutate) -> None:
    index = ChildJoinIndex()
    index["other"] = _entries("p1")
    with pytest.raises(TypeError):
        mutate(index)
    assert index.tracked_per_parent == {"p1": 1}
