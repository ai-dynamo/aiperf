# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared lifecycle for timer-held DAG child continuations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from aiperf.credit.dispatch import ChildDispatchResult

if TYPE_CHECKING:
    from aiperf.credit.issuer import CreditIssuer
    from aiperf.credit.structs import TurnToSend
    from aiperf.timing.branch_orchestrator import BranchOrchestrator


async def issue_parked_child_continuation(
    turn: TurnToSend,
    *,
    credit_issuer: CreditIssuer,
    branch_orchestrator: BranchOrchestrator | None,
) -> None:
    """Claim a timer-held child and drain its tracking only on refusal.

    A sending cutoff may have retired the child before its timer fires.
    Issued and deferred dispatches retain the child's dependency edges.
    """
    if (
        branch_orchestrator is not None
        and not branch_orchestrator.try_claim_parked_child_turn(turn.x_correlation_id)
    ):
        return
    result = ChildDispatchResult.normalize(
        await credit_issuer.dispatch_child_turn(turn)
    )
    if result is ChildDispatchResult.REJECTED and branch_orchestrator is not None:
        await branch_orchestrator.on_child_stopped(turn.x_correlation_id)
