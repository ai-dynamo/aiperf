# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for PhaseOrchestrator initialization, cancellation, and phase configuration."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from aiperf.common.enums import CreditPhase
from aiperf.common.models import ConversationMetadata, DatasetMetadata, TurnMetadata
from aiperf.common.monotonic_clock import MonotonicClock
from aiperf.common.utils import yield_to_event_loop
from aiperf.credit.structs import Credit
from aiperf.plugin.enums import ArrivalPattern, DatasetSamplingStrategy, TimingMode
from aiperf.timing.config import CreditPhaseConfig, TimingConfig
from aiperf.timing.phase.publisher import PhasePublisher
from aiperf.timing.phase_orchestrator import PhaseOrchestrator
from tests.unit.timing.conftest import (
    MockCreditRouter,
    OrchestratorHarness,
    make_phase_config,
    make_timing_config,
)


def make_dataset(num_convs: int = 3, turns: int = 1) -> DatasetMetadata:
    convs = [
        ConversationMetadata(
            conversation_id=f"conv-{i}", turns=[TurnMetadata() for _ in range(turns)]
        )
        for i in range(num_convs)
    ]
    return DatasetMetadata(
        conversations=convs, sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL
    )


def make_router() -> MagicMock:
    r = MagicMock()
    r.clock = MonotonicClock()
    r.send_credit = AsyncMock()
    r.cancel_all_credits = AsyncMock()
    r.mark_credits_complete = MagicMock()
    r.set_return_callback = MagicMock()
    r.set_first_token_callback = MagicMock()
    r.reset = MagicMock()
    return r


def make_publisher() -> MagicMock:
    p = MagicMock()
    p.publish_phase_start = AsyncMock()
    p.publish_phase_complete = AsyncMock()
    p.publish_phase_sending_complete = AsyncMock()
    p.publish_progress = AsyncMock()
    p.publish_credits_complete = AsyncMock()
    return p


@pytest.mark.asyncio
class TestOrchestratorInit:
    """Tests for PhaseOrchestrator initialization behavior."""

    async def test_registers_callbacks_with_router(self) -> None:
        """Orchestrator registers credit return and first token callbacks during init."""
        router = make_router()
        orch = PhaseOrchestrator(
            config=make_timing_config(
                TimingMode.REQUEST_RATE, request_count=5, request_rate=10.0
            ),
            phase_publisher=make_publisher(),
            credit_router=router,
            dataset_metadata=make_dataset(3, 2),
        )
        router.set_return_callback.assert_called_once_with(
            orch._callback_handler.on_credit_return
        )
        router.set_first_token_callback.assert_called_once_with(
            orch._callback_handler.on_first_token
        )

    async def test_conversation_source_samples_from_dataset(self) -> None:
        """Conversation source is initialized and can sample conversations."""
        cfg = make_timing_config(
            TimingMode.REQUEST_RATE, request_count=5, request_rate=10.0
        )
        orch = PhaseOrchestrator(
            config=cfg,
            phase_publisher=make_publisher(),
            credit_router=make_router(),
            dataset_metadata=make_dataset(3, 2),
        )
        await orch.initialize()
        sampled = orch.conversation_source.next()
        assert sampled is not None
        assert sampled.conversation_id.startswith("conv-")


@pytest.mark.asyncio
class TestCancellation:
    """Tests for PhaseOrchestrator cancellation behavior."""

    async def test_cancel_cancels_router_credits(self) -> None:
        """Calling cancel() triggers cancellation of all in-flight credits."""
        router = make_router()
        cfg = make_timing_config(
            TimingMode.REQUEST_RATE, request_count=5, request_rate=10.0
        )
        orch = PhaseOrchestrator(
            config=cfg,
            phase_publisher=make_publisher(),
            credit_router=router,
            dataset_metadata=make_dataset(3, 2),
        )
        await orch.initialize()
        await orch.cancel()
        router.cancel_all_credits.assert_called_once()

    async def test_cancel_can_be_called_multiple_times(self) -> None:
        """Calling cancel() multiple times does not raise errors."""
        router = make_router()
        cfg = make_timing_config(
            TimingMode.REQUEST_RATE, request_count=5, request_rate=10.0
        )
        orch = PhaseOrchestrator(
            config=cfg,
            phase_publisher=make_publisher(),
            credit_router=router,
            dataset_metadata=make_dataset(3, 2),
        )
        await orch.initialize()
        await orch.cancel()
        await orch.cancel()
        assert router.cancel_all_credits.call_count == 2


@pytest.mark.asyncio
class TestPhaseConfig:
    """Tests for phase configuration handling."""

    async def test_warmup_and_profiling_phases_in_order(self) -> None:
        """When both warmup and profiling are configured, they execute in order."""
        warmup = make_phase_config(
            CreditPhase.WARMUP,
            TimingMode.REQUEST_RATE,
            request_count=5,
            request_rate=10.0,
        )
        profiling = make_phase_config(
            CreditPhase.PROFILING,
            TimingMode.REQUEST_RATE,
            request_count=10,
            request_rate=10.0,
        )
        cfg = TimingConfig(phase_configs=[warmup, profiling])
        orch = PhaseOrchestrator(
            config=cfg,
            phase_publisher=make_publisher(),
            credit_router=make_router(),
            dataset_metadata=make_dataset(3, 2),
        )
        await orch.initialize()
        phases = [pc.phase for pc in orch._ordered_phase_configs]
        assert phases == [CreditPhase.WARMUP, CreditPhase.PROFILING]

    @pytest.mark.parametrize(
        "limits",
        [
            {"concurrency": 1, "expected_num_sessions": 1},
            {"concurrency": 1, "total_expected_requests": 2},
            {"concurrency": 2, "total_expected_requests": 2, "request_concurrency": 1},
            {"concurrency": 2, "total_expected_requests": 2, "prefill_concurrency": 1},
        ],
        ids=["sessions", "requests", "request-slot", "prefill-slot"],
    )
    async def test_profiling_starts_with_next_conversation_after_warmup(
        self, limits: dict[str, int]
    ) -> None:
        class DelayedRouter(MockCreditRouter):
            async def _do_return(self, credit: Credit) -> None:
                # Let the rate loop poll while the first turn holds its slots.
                await yield_to_event_loop()
                await yield_to_event_loop()
                await self.return_credit(credit, first_token_sent=False)

        phases = [
            CreditPhaseConfig(
                phase=phase,
                timing_mode=TimingMode.REQUEST_RATE,
                arrival_pattern=ArrivalPattern.CONCURRENCY_BURST,
                **limits,
            )
            for phase in (CreditPhase.WARMUP, CreditPhase.PROFILING)
        ]
        router = DelayedRouter()
        orch = PhaseOrchestrator(
            config=make_timing_config(phase_configs=phases),
            phase_publisher=PhasePublisher(
                pub_client=AsyncMock(),
                service_id="test",
                profile_cancel_sender=AsyncMock(),
            ),
            credit_router=router,
            dataset_metadata=make_dataset(num_convs=2, turns=2),
        )
        harness = OrchestratorHarness(orchestrator=orch, router=router)
        await harness.run_with_auto_return()

        assert [
            (c.phase, c.conversation_id, c.turn_index) for c in harness.sent_credits
        ] == [
            (CreditPhase.WARMUP, "conv-0", 0),
            (CreditPhase.WARMUP, "conv-0", 1),
            (CreditPhase.PROFILING, "conv-1", 0),
            (CreditPhase.PROFILING, "conv-1", 1),
        ]

    async def test_profiling_only_excludes_warmup(self) -> None:
        """When only profiling is configured, warmup phase is not present."""
        cfg = make_timing_config(
            TimingMode.REQUEST_RATE, request_count=5, request_rate=10.0
        )
        orch = PhaseOrchestrator(
            config=cfg,
            phase_publisher=make_publisher(),
            credit_router=make_router(),
            dataset_metadata=make_dataset(3, 2),
        )
        await orch.initialize()
        phases = [pc.phase for pc in orch._ordered_phase_configs]
        assert CreditPhase.PROFILING in phases
        assert CreditPhase.WARMUP not in phases
