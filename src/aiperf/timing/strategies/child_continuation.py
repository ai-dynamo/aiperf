# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared DAG child-continuation dispatch helpers for timing strategies."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from aiperf.credit.dispatch import ChildDispatchResult

if TYPE_CHECKING:
    from aiperf.credit.issuer import CreditIssuer
    from aiperf.credit.structs import Credit, TurnToSend
    from aiperf.timing.branch_orchestrator import BranchOrchestrator


async def issue_child_continuation_or_release(
    credit_issuer: CreditIssuer,
    branch_orchestrator: BranchOrchestrator | None,
    turn: TurnToSend,
    child_returning_credit: Credit,
    *,
    log_exception: Callable[[str], None],
) -> None:
    """Issue a child continuation turn, releasing it from join tracking on refusal.

    ``CreditCallbackHandler`` already gates non-final child returns behind
    ``can_send_child_turn`` and routes stop-blocked ones to
    ``BranchOrchestrator.on_child_stopped`` directly. This helper covers the
    residual race where the cap is reached between that gate check and this
    issuance (e.g. a delay-deferred continuation arrives after the cap fires,
    or another in-flight credit pushes ``requests_sent`` past the cap during a
    yield window).

    Uses ``dispatch_child_turn`` rather than ``issue_credit`` because the
    latter's False return conflates refusal with issuing the final credit.
    """
    result = ChildDispatchResult.normalize(
        await credit_issuer.dispatch_child_turn(turn)
    )
    if result is ChildDispatchResult.REJECTED and branch_orchestrator is not None:
        try:
            await branch_orchestrator.on_child_stopped(
                child_returning_credit.x_correlation_id
            )
        except Exception:
            log_exception(
                f"on_child_stopped failed for x_correlation_id="
                f"{child_returning_credit.x_correlation_id}"
            )


async def issue_parked_child_continuation(
    credit_issuer: CreditIssuer,
    branch_orchestrator: BranchOrchestrator | None,
    turn: TurnToSend,
    child_returning_credit: Credit,
    *,
    log_exception: Callable[[str], None],
) -> None:
    """Timer body for a delayed child continuation parked with the orchestrator.

    If ``PhaseRunner`` cancelled this timer at the sending cutoff, the
    orchestrator has already stopped the child, so nothing is dispatched.
    """
    if branch_orchestrator is None or branch_orchestrator.try_claim_parked_child_turn(
        child_returning_credit.x_correlation_id
    ):
        await issue_child_continuation_or_release(
            credit_issuer,
            branch_orchestrator,
            turn,
            child_returning_credit,
            log_exception=log_exception,
        )
