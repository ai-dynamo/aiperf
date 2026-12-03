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
from aiperf.plugin.enums import DatasetSamplingStrategy


def metadata_for(
    graph: dict[str, list[str]], virtual: set[str], pre: bool = False
) -> DatasetMetadata:
    """Project valid branch topology with one turn per template."""
    children = {child for targets in graph.values() for child in targets}
    conversations = []
    for cid, targets in graph.items():
        branches = [
            ConversationBranchInfo(
                branch_id=f"{cid}:0:spawn{index}",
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
                        branch_ids=[b.branch_id for b in branches],
                    )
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
        ({"a": ["c", "c"], "c": []}, set(), False, 3),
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
