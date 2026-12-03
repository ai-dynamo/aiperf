# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finite replay counts instantiate shared DAG templates on every branch edge."""

import pytest

from aiperf.common.enums import ConversationBranchMode
from aiperf.common.models.branch import ConversationBranchInfo
from aiperf.common.models.dataset_models import (
    ConversationMetadata,
    DatasetMetadata,
    TurnMetadata,
)
from aiperf.common.validators.orchestrator_v1 import validate_for_orchestrator_v1
from aiperf.plugin.enums import DatasetSamplingStrategy


def metadata_for(
    graph: dict[str, list[str]], virtual: set[str], pre: bool = False
) -> DatasetMetadata:
    """Project a branch graph, placing repeated invocations on separate turns."""
    children = {child for targets in graph.values() for child in targets}
    conversations = []
    for cid, targets in graph.items():
        repeated_rounds = len(targets) != len(set(targets))
        branches = [
            ConversationBranchInfo(
                branch_id=f"{cid}:{index if repeated_rounds else 0}:spawn{index}",
                child_conversation_ids=[child],
                mode=ConversationBranchMode.SPAWN,
                dispatch_timing="pre" if pre else "post",
                is_background=pre,
            )
            for index, child in enumerate(targets)
        ]
        conversations.append(
            ConversationMetadata(
                conversation_id=cid,
                is_root=cid not in children,
                branches=branches,
                turns=[
                    TurnMetadata(
                        no_request=cid in virtual,
                        branch_ids=[
                            branch.branch_id
                            for index, branch in enumerate(branches)
                            if not repeated_rounds or index == turn
                        ],
                    )
                    for turn in range(len(branches) if repeated_rounds else 1)
                ],
            )
        )
    return DatasetMetadata(
        conversations=conversations,
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


@pytest.mark.parametrize(
    "graph,virtual,pre,expected",
    [
        ({"a": [], "b": []}, set(), False, 2),
        ({"a": ["c"], "c": []}, set(), False, 2),
        ({"a": ["c"], "b": ["c"], "c": []}, set(), False, 4),
        ({"a": ["c"], "b": ["c"], "c": ["d"], "d": []}, set(), False, 6),
        ({"a": ["c", "c"], "c": []}, set(), False, 4),
        ({"a": ["c"], "b": ["c"], "c": []}, {"a", "b"}, False, 2),
        ({"a": ["c"], "b": ["c"], "c": ["d"], "d": []}, {"c"}, False, 4),
        ({"a": ["c"], "b": ["c"], "c": []}, set(), True, 4),
    ],
)
def test_replay_count_expands_each_instance(graph, virtual, pre, expected) -> None:
    assert metadata_for(graph, virtual, pre).total_request_count == expected


def test_replay_count_does_not_depend_on_python_recursion_depth() -> None:
    graph = {str(i): [str(i + 1)] for i in range(1100)}
    graph["1100"] = []
    assert metadata_for(graph, set()).total_request_count == 1101


def test_dormant_branch_does_not_add_unscheduled_requests() -> None:
    metadata = metadata_for(
        {"root": ["active", "unused"], "active": [], "unused": []}, set()
    )
    root = metadata.conversations[0]
    root.turns[0].branch_ids = [root.branches[0].branch_id]
    validate_for_orchestrator_v1(metadata)
    assert metadata.total_request_count == 2


def test_dormant_cycle_is_not_a_runtime_cycle() -> None:
    metadata = metadata_for({"a": ["b"], "b": ["a"]}, set())
    metadata.conversations[0].is_root = True
    for conversation in metadata.conversations:
        conversation.turns[0].branch_ids = []
    validate_for_orchestrator_v1(metadata)
    assert metadata.total_request_count == 1


def test_empty_parent_does_not_dispatch_dormant_children() -> None:
    metadata = metadata_for({"parent": ["child"], "child": []}, set())
    metadata.conversations[0].turns = []
    validate_for_orchestrator_v1(metadata)
    assert metadata.total_request_count == 0


@pytest.mark.parametrize("pre,expected", [(False, 4), (True, 3)])
def test_reused_descriptor_matches_post_and_pre_dispatch(
    pre: bool, expected: int
) -> None:
    metadata = metadata_for({"parent": ["child"], "child": []}, set(), pre=pre)
    parent = metadata.conversations[0]
    parent.turns.append(TurnMetadata(branch_ids=list(parent.turns[0].branch_ids)))
    validate_for_orchestrator_v1(metadata)
    assert metadata.total_request_count == expected
