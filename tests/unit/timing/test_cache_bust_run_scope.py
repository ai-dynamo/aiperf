# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``CacheBustScope.RUN``: one marker per play index, minted by the source."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from msgspec.structs import replace
from pytest import param

from aiperf.common.enums import (
    CacheBustScope,
    CacheBustTarget,
    ConversationBranchMode,
    CreditPhase,
)
from aiperf.common.models import (
    ConversationBranchInfo,
    ConversationMetadata,
    DatasetMetadata,
    TurnMetadata,
)
from aiperf.config import BenchmarkConfig, BenchmarkRun
from aiperf.plugin import plugins
from aiperf.plugin.enums import DatasetSamplingStrategy, PluginType, TimingMode
from aiperf.timing.branch_orchestrator import BranchOrchestrator
from aiperf.timing.config import CreditPhaseConfig
from aiperf.timing.conversation_source import ConversationSource
from aiperf.timing.phase_orchestrator import PhaseOrchestrator
from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy
from aiperf.timing.strategies.cache_bust import resolve_tree_marker
from aiperf.timing.trajectory_source import (
    CacheBustLedger,
    ConversationState,
    Trajectory,
    TrajectorySnapshot,
    TrajectorySource,
)
from tests.unit.timing.conftest import make_credit

T = CacheBustTarget.FIRST_TURN_PREFIX


def _source(
    conversations: list[ConversationMetadata],
    scope: CacheBustScope = CacheBustScope.RUN,
) -> ConversationSource:
    ds = DatasetMetadata(
        conversations=conversations,
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    sampler = plugins.get_class(PluginType.DATASET_SAMPLER, ds.sampling_strategy)(
        conversation_ids=[c.conversation_id for c in conversations if c.is_root]
    )
    return ConversationSource(
        ds,
        sampler,
        benchmark_id="bench",
        cache_bust_target=T,
        cache_bust_scope=scope,
    )


def _flat(*ids: str) -> list[ConversationMetadata]:
    return [
        ConversationMetadata(conversation_id=cid, turns=[TurnMetadata()]) for cid in ids
    ]


class TestConversationSourceRunScope:
    def test_next_wrapping_dataset_shares_marker_per_play_index(self) -> None:
        src = _source(_flat("A", "B", "C"))
        a0, b0, c0, a1, b1 = (src.next().cache_bust_marker for _ in range(5))
        assert a0 == b0 == c0
        assert a1 == b1
        assert a0 != a1

    def test_play_scope_gives_every_session_its_own_marker(self) -> None:
        src = _source(_flat("A", "B", "C"), CacheBustScope.PLAY)
        markers = [src.next().cache_bust_marker for _ in range(5)]
        assert len(set(markers)) == 5

    def test_two_sources_mint_different_markers(self) -> None:
        first = _source(_flat("A")).next().cache_bust_marker
        second = _source(_flat("A")).next().cache_bust_marker
        assert first != second

    @pytest.mark.parametrize(
        "scope,distinct",
        [
            param(CacheBustScope.RUN, 2, id="run_counts_a_new_play"),
            param(CacheBustScope.PLAY, 1, id="play_reuses_stored_marker"),
        ],
    )  # fmt: skip
    def test_session_for_conversation_repeated_caller_named_id(
        self, scope: CacheBustScope, distinct: int
    ) -> None:
        """A second fixed-schedule phase sends the same correlation id again."""
        src = _source(_flat("A"), scope)
        markers = {
            src.session_for_conversation(
                "A", x_correlation_id="fixed-schedule-A"
            ).cache_bust_marker
            for _ in range(2)
        }
        assert len(markers) == distinct

    def test_next_reused_user_id_gets_its_own_conversations_play_index(self) -> None:
        """A user id left over from warmup must not hand its marker to the
        next phase's user of the same id, who plays a different conversation."""
        src = _source(_flat("A", "B"))
        warmup_user = src.next(x_correlation_id="1")
        profiling_user = src.next(x_correlation_id="1")
        assert (warmup_user.conversation_id, profiling_user.conversation_id) == (
            "A",
            "B",
        )
        replay_of_a = src.session_for_conversation("A")
        assert profiling_user.cache_bust_marker == warmup_user.cache_bust_marker
        assert replay_of_a.cache_bust_marker != warmup_user.cache_bust_marker
        assert src._cache_bust_markers == {}


def _dag(mode: ConversationBranchMode, *, pre: bool = False) -> list:
    """Roots A and B each spawn the shared child C from turn 0."""

    def root(cid: str) -> ConversationMetadata:
        branch = ConversationBranchInfo(
            branch_id=f"{cid}:b",
            child_conversation_ids=["C"],
            mode=mode,
            is_background=True,
            dispatch_timing="pre" if pre else "post",
        )
        return ConversationMetadata(
            conversation_id=cid,
            turns=[TurnMetadata(branch_ids=[branch.branch_id]), TurnMetadata()],
            branches=[branch],
        )

    child = ConversationMetadata(
        conversation_id="C", turns=[TurnMetadata()], is_root=False
    )
    return [root("A"), root("B"), child]


def _orchestrator(src: ConversationSource) -> tuple[BranchOrchestrator, AsyncMock]:
    issuer = MagicMock()
    issuer.dispatch_first_turn = AsyncMock(return_value=True)
    issuer.dispatch_join_turn = AsyncMock(return_value=True)
    orch = BranchOrchestrator(
        conversation_source=src, credit_issuer=issuer, cache_bust_target=T
    )
    return orch, issuer.dispatch_first_turn


def _child_markers(dispatch: AsyncMock) -> list[str | None]:
    return [call.args[0].cache_bust_marker for call in dispatch.await_args_list]


async def _return_turn_0(orch: BranchOrchestrator, root_id: str, marker: str) -> None:
    credit = replace(
        make_credit(conv_id=root_id, turn=0, num_turns=2),
        cache_bust_marker=marker,
        cache_bust_target=T,
    )
    await orch.intercept(credit)


class TestBranchOrchestratorRunScope:
    @pytest.mark.asyncio
    async def test_intercept_shared_spawn_child_gets_its_own_play_index(self) -> None:
        src = _source(_dag(ConversationBranchMode.SPAWN))
        orch, dispatch = _orchestrator(src)
        root_marker = src.next().cache_bust_marker
        assert src.next().cache_bust_marker == root_marker

        await _return_turn_0(orch, "A", root_marker)
        await _return_turn_0(orch, "B", root_marker)

        first, second = _child_markers(dispatch)
        assert first == root_marker
        assert second != first

    @pytest.mark.asyncio
    async def test_intercept_spawn_child_takes_parent_marker_under_play(self) -> None:
        src = _source(_dag(ConversationBranchMode.SPAWN), CacheBustScope.PLAY)
        orch, dispatch = _orchestrator(src)

        await _return_turn_0(orch, "A", "marker-a")
        await _return_turn_0(orch, "B", "marker-b")

        assert _child_markers(dispatch) == ["marker-a", "marker-b"]

    @pytest.mark.asyncio
    async def test_intercept_fork_child_keeps_parent_marker_under_run(self) -> None:
        src = _source(_dag(ConversationBranchMode.FORK))
        orch, dispatch = _orchestrator(src)

        await _return_turn_0(orch, "A", "marker-a")

        assert _child_markers(dispatch) == ["marker-a"]
        assert src._play_counts == {}

    @pytest.mark.asyncio
    async def test_intercept_agentic_child_keeps_tree_marker_under_run(self) -> None:
        """With a ledger wired (agentic replay) the tree stays one cache domain."""
        src = _source(_dag(ConversationBranchMode.SPAWN))
        orch, dispatch = _orchestrator(src)
        orch._marker_ledger = CacheBustLedger()

        await _return_turn_0(orch, "A", "tree-marker")

        assert _child_markers(dispatch) == ["tree-marker"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "scope,distinct",
        [
            param(CacheBustScope.RUN, 4, id="run_each_start_is_a_new_play"),
            param(CacheBustScope.PLAY, 1, id="play_reuses_one_marker"),
        ],
    )  # fmt: skip
    async def test_dispatch_pre_session_branches_two_phases(
        self, scope: CacheBustScope, distinct: int
    ) -> None:
        """Roots A and B both pre-spawn C, once per profiling phase."""
        src = _source(_dag(ConversationBranchMode.SPAWN, pre=True), scope)
        markers: list[str | None] = []
        for _phase in range(2):
            orch, dispatch = _orchestrator(src)
            await orch.dispatch_pre_session_branches()
            markers += _child_markers(dispatch)
        assert len(markers) == 4
        assert len(set(markers)) == distinct


def _resolve(src: ConversationSource, ledger: CacheBustLedger, root_corr: str, **kw):
    return resolve_tree_marker(
        ledger,
        root_corr,
        benchmark_id="bench",
        trajectory_index=kw.get("lane", 0),
        conversation_id=kw.get("member", "trace"),
        target=T,
        run_scope_mint=lambda: src.mint_run_scope_marker(kw.get("trace", "trace")),
    )


class TestAgenticTreeRunScope:
    def test_resolve_tree_marker_two_lanes_on_one_trace_differ(self) -> None:
        src, ledger = _source(_flat("trace")), CacheBustLedger()
        lane_0 = _resolve(src, ledger, "root-0", lane=0)
        lane_1 = _resolve(src, ledger, "root-1", lane=1)
        assert lane_0 != lane_1
        assert ledger.recycle_pass == {}

    def test_resolve_tree_marker_live_tree_keeps_marker(self) -> None:
        """Subagents, and a tree continuing from warmup into profiling."""
        src, ledger = _source(_flat("trace")), CacheBustLedger()
        root = _resolve(src, ledger, "root-0")
        subagent = _resolve(src, ledger, "root-0", member="trace::sa:x")
        assert root == subagent
        assert src._play_counts == {"trace": 1}

    def test_resolve_tree_marker_drained_tree_mints_next_play(self) -> None:
        src, ledger = _source(_flat("trace")), CacheBustLedger()
        first = _resolve(src, ledger, "root-0")
        del ledger.session_marker["root-0"]
        assert _resolve(src, ledger, "root-0") != first

    def test_resolve_tree_marker_different_traces_share_play_index_marker(self) -> None:
        src, ledger = _source(_flat("t1", "t2")), CacheBustLedger()
        assert _resolve(src, ledger, "r1", trace="t1") == _resolve(
            src, ledger, "r2", trace="t2"
        )

    def test_mint_marker_for_session_keys_play_index_by_root_trace(self) -> None:
        """A child id unrelated to its root resolving first must still count
        against the root trace, so two concurrent trees of one trace differ."""
        src = _source(_flat("trace"))
        ledger = CacheBustLedger()
        strategy = SimpleNamespace(
            conversation_source=src,
            _cache_bust_ledger=ledger,
            _benchmark_id="bench",
            _cache_bust_target=T,
        )
        mint = AgenticReplayStrategy._mint_marker_for_session
        tree_0 = mint(strategy, "root-0", "unrelated-child-a", 0, root_trace_id="trace")
        tree_1 = mint(strategy, "root-1", "unrelated-child-b", 1, root_trace_id="trace")
        assert tree_0 != tree_1
        assert src._play_counts == {"trace": 2}


def _run(scope: str) -> BenchmarkRun:
    cfg = BenchmarkConfig.model_validate(
        {
            "models": ["test-model"],
            "endpoint": {"type": "chat", "urls": ["http://localhost:8000"]},
            "datasets": [
                {
                    "name": "default",
                    "type": "synthetic",
                    "prompts": {"cache_bust": {"target": T, "scope": scope}},
                }
            ],
            "phases": [
                {
                    "name": "profiling",
                    "type": "concurrency",
                    "concurrency": 1,
                    "requests": 1,
                }
            ],
        }
    )
    return BenchmarkRun(
        benchmark_id="bench",
        cfg=cfg,
        artifact_dir=cfg.artifacts.dir,
        random_seed=None,
        variables={},
    )


class TestScopeWiring:
    @pytest.mark.parametrize("scope", [CacheBustScope.PLAY, CacheBustScope.RUN])
    def test_phase_orchestrator_passes_config_scope_to_source(
        self, scope: CacheBustScope
    ) -> None:
        phase = CreditPhaseConfig(
            phase=CreditPhase.PROFILING,
            phase_name="profiling",
            timing_mode=TimingMode.REQUEST_RATE,
            concurrency=1,
        )
        orch = PhaseOrchestrator(
            config=SimpleNamespace(
                phase_configs=[phase], request_cancellation=MagicMock(), urls=[]
            ),
            phase_publisher=MagicMock(),
            credit_router=MagicMock(),
            dataset_metadata=DatasetMetadata(
                conversations=_flat("A", "B"),
                sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
            ),
            service_id="test-orchestrator",
            run=_run(str(scope)),
        )
        source = orch._conversation_source
        assert source.cache_bust_scope == scope
        shared = source.next().cache_bust_marker == source.next().cache_bust_marker
        assert shared is (scope == CacheBustScope.RUN)

    def test_trajectory_source_forwards_target_and_scope(self) -> None:
        conversations = [
            ConversationMetadata(
                conversation_id="trace", turns=[TurnMetadata(), TurnMetadata()]
            )
        ]
        ds = DatasetMetadata(
            conversations=conversations,
            sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
        )
        sampler = plugins.get_class(PluginType.DATASET_SAMPLER, ds.sampling_strategy)(
            conversation_ids=["trace"]
        )
        source = TrajectorySource(
            dataset_metadata=ds,
            dataset_sampler=sampler,
            concurrency=1,
            random_seed=0,
            cache_bust_enabled=True,
            cache_bust_target=T,
            cache_bust_scope=CacheBustScope.RUN,
        )
        assert source.cache_bust_scope == CacheBustScope.RUN
        assert source.mint_run_scope_marker("trace") is not None

    @pytest.mark.asyncio
    async def test_snapshot_dispatch_counts_plays_under_the_trajectory_root(
        self,
    ) -> None:
        """Two lanes replay one trace; in each snapshot a subagent whose id is
        unrelated to the root resolves first. Both trees must count against the
        root trace and so get different markers."""
        conversations = [
            ConversationMetadata(
                conversation_id="trace", turns=[TurnMetadata(), TurnMetadata()]
            ),
            ConversationMetadata(
                conversation_id="unrelated-child",
                turns=[TurnMetadata()],
                is_root=False,
            ),
        ]
        ds = DatasetMetadata(
            conversations=conversations,
            sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
        )
        sampler = plugins.get_class(PluginType.DATASET_SAMPLER, ds.sampling_strategy)(
            conversation_ids=["trace"]
        )
        src = TrajectorySource(
            dataset_metadata=ds,
            dataset_sampler=sampler,
            concurrency=2,
            random_seed=0,
            cache_bust_enabled=True,
            cache_bust_target=T,
            cache_bust_scope=CacheBustScope.RUN,
        )
        trajectories = []
        for lane in range(2):
            root_corr = f"root-{lane}"
            child = ConversationState(
                conversation_id="unrelated-child",
                x_correlation_id=f"child-{lane}",
                next_turn_index=0,
                agent_depth=1,
                parent_correlation_id=root_corr,
                root_correlation_id=root_corr,
                branch_mode=ConversationBranchMode.SPAWN,
            )
            root = ConversationState(
                conversation_id="trace",
                x_correlation_id=root_corr,
                next_turn_index=0,
                root_correlation_id=root_corr,
            )
            trajectories.append(
                Trajectory(
                    conversation_id="trace",
                    start_turn_index=0,
                    snapshot=TrajectorySnapshot(t_star_ms=0.0, states=(child, root)),
                )
            )
        src.trajectories = trajectories
        ledger = src.cache_bust_ledger
        config = MagicMock(phase=CreditPhase.PROFILING, finite_replay=False)
        strategy = AgenticReplayStrategy(
            config=config,
            conversation_source=src,
            scheduler=MagicMock(),
            stop_checker=MagicMock(),
            credit_issuer=AsyncMock(),
            lifecycle=MagicMock(),
            run=_run("run"),
        )
        strategy.branch_orchestrator = None

        for lane, trajectory in enumerate(trajectories):
            await strategy._dispatch_accelerated_trajectory(trajectory, lane)

        assert src._play_counts == {"trace": 2}
        assert ledger.session_marker["root-0"] != ledger.session_marker["root-1"]
