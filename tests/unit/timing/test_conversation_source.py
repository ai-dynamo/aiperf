# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest

from aiperf.common.enums import CacheBustTarget
from aiperf.common.models import ConversationMetadata, DatasetMetadata, TurnMetadata
from aiperf.plugin import plugins
from aiperf.plugin.enums import DatasetSamplingStrategy, PluginType
from aiperf.timing.conversation_source import ConversationSource, SampledSession
from tests.unit.timing.conftest import make_credit


def _mk_source(
    ds: DatasetMetadata,
    *,
    cache_bust_target: CacheBustTarget = CacheBustTarget.NONE,
) -> ConversationSource:
    SamplerClass = plugins.get_class(PluginType.DATASET_SAMPLER, ds.sampling_strategy)
    sampler = SamplerClass(
        conversation_ids=[c.conversation_id for c in ds.conversations],
    )
    return ConversationSource(
        ds,
        sampler,
        benchmark_id="test-benchmark",
        cache_bust_target=cache_bust_target,
    )


@pytest.fixture
def ds():
    return DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="c1",
                turns=[TurnMetadata(timestamp_ms=0.0), TurnMetadata(delay_ms=100.0)],
            ),
            ConversationMetadata(
                conversation_id="c2", turns=[TurnMetadata(timestamp_ms=50.0)]
            ),
            ConversationMetadata(
                conversation_id="c3",
                turns=[
                    TurnMetadata(timestamp_ms=100.0),
                    TurnMetadata(delay_ms=50.0),
                    TurnMetadata(delay_ms=75.0),
                ],
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


@pytest.fixture
def src(ds):
    return _mk_source(ds)


class TestConversationSource:
    def test_next_returns_sampled_session(self, src):
        s = src.next()
        assert isinstance(s, SampledSession)
        assert s.conversation_id in ["c1", "c2", "c3"]
        assert s.metadata is not None
        assert len(s.x_correlation_id) == 36

    def test_unique_correlation_ids(self, src):
        assert src.next().x_correlation_id != src.next().x_correlation_id

    def test_sequential_order(self, ds):
        src = _mk_source(ds)
        assert [src.next().conversation_id for _ in range(3)] == ["c1", "c2", "c3"]

    def test_peek_preserves_session_identity_and_order(
        self, ds: DatasetMetadata
    ) -> None:
        ds.conversations[0].turns[0] = TurnMetadata(no_request=True)
        src = _mk_source(ds, cache_bust_target=CacheBustTarget.FIRST_TURN_PREFIX)
        reference = _mk_source(ds, cache_bust_target=CacheBustTarget.FIRST_TURN_PREFIX)

        assert src.next_skips_request_slot()
        assert src.next_skips_request_slot()
        src.start_full_pass()
        first = src.next(x_correlation_id="user")
        assert first == reference.next(x_correlation_id="user")
        assert not src.next_skips_request_slot()
        assert src.next().conversation_id == "c2"

    def test_get_metadata_returns_conversation(self, src):
        m = src.get_metadata("c1")
        assert m.conversation_id == "c1"
        assert len(m.turns) == 2

    def test_get_metadata_raises_for_invalid(self, src):
        with pytest.raises(KeyError, match="No metadata for conversation bad"):
            src.get_metadata("bad")

    def test_cache_bust_marker_is_unique_for_consecutive_sessions(
        self, ds: DatasetMetadata
    ) -> None:
        src = _mk_source(ds, cache_bust_target=CacheBustTarget.FIRST_TURN_PREFIX)
        first = src.next(x_correlation_id="session-1")
        second = src.next(x_correlation_id="session-2")

        assert first.cache_bust_marker is not None
        assert first.cache_bust_marker != second.cache_bust_marker

    def test_cache_bust_marker_propagates_through_build_first_turn(
        self, ds: DatasetMetadata
    ) -> None:
        src = _mk_source(ds, cache_bust_target=CacheBustTarget.FIRST_TURN_PREFIX)
        session = src.next(x_correlation_id="session-1")

        assert session.build_first_turn().cache_bust_marker == session.cache_bust_marker

    def test_cache_bust_target_propagates_through_build_turn_at_index(
        self, ds: DatasetMetadata
    ) -> None:
        src = _mk_source(ds, cache_bust_target=CacheBustTarget.FIRST_TURN_PREFIX)
        session = src.next(x_correlation_id="session-1")

        assert (
            session.build_turn_at_index(0).cache_bust_target
            == CacheBustTarget.FIRST_TURN_PREFIX
        )

    def test_cache_bust_marker_is_stable_for_explicit_session_id(
        self, ds: DatasetMetadata
    ) -> None:
        src = _mk_source(ds, cache_bust_target=CacheBustTarget.FIRST_TURN_PREFIX)
        first = src.session_for_conversation("c1", x_correlation_id="session-1")
        second = src.session_for_conversation("c2", x_correlation_id="session-1")
        assert first.cache_bust_marker == second.cache_bust_marker

    def test_cache_bust_disabled_does_not_retain_session_markers(
        self, ds: DatasetMetadata
    ) -> None:
        src = _mk_source(ds)

        src.next(x_correlation_id="session-1")

        assert src._cache_bust_markers == {}


class TestMultiTurn:
    @pytest.fixture
    def mt_src(self):
        ds = DatasetMetadata(
            conversations=[
                ConversationMetadata(
                    conversation_id="mt",
                    turns=[
                        TurnMetadata(timestamp_ms=1000.0),
                        TurnMetadata(delay_ms=50.0),
                        TurnMetadata(delay_ms=100.0),
                    ],
                )
            ],
            sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
        )
        return _mk_source(ds)

    @pytest.mark.parametrize("turn,exp_delay", [(0, 50.0), (1, 100.0)])  # fmt: skip
    def test_get_next_turn_metadata(self, mt_src, turn, exp_delay):
        cr = make_credit(conv_id="mt", turn=turn, is_final=False)
        assert mt_src.get_next_turn_metadata(cr).delay_ms == exp_delay

    def test_raises_when_no_next_turn(self, mt_src):
        cr = make_credit(conv_id="mt", turn=2, is_final=True)
        with pytest.raises(ValueError, match="No turn 3"):
            mt_src.get_next_turn_metadata(cr)


def test_start_full_pass_discards_lookahead_when_sampler_realigns(ds) -> None:
    sampler = Mock()
    sampler.next_conversation_id.side_effect = ["c1", "c2"]
    src = ConversationSource(ds, sampler)
    assert not src.next_skips_request_slot()
    src.start_full_pass()
    sampler.start_full_pass.assert_called_once_with()
    assert src.next().conversation_id == "c2"


def test_start_full_pass_after_shuffle_draws_covers_every_conversation(ds) -> None:
    src = _mk_source(
        ds.model_copy(update={"sampling_strategy": DatasetSamplingStrategy.SHUFFLE})
    )
    src.next()

    src.start_full_pass()

    assert sorted(src.next().conversation_id for _ in range(3)) == ["c1", "c2", "c3"]


def test_start_full_pass_sampler_without_hook_is_noop(ds) -> None:
    class ProtocolOnlySampler:
        def __init__(self, conversation_ids: list[str]) -> None:
            self._ids = conversation_ids

        def next_conversation_id(self) -> str:
            return self._ids[0]

    src = ConversationSource(ds, ProtocolOnlySampler(["c1", "c2", "c3"]))

    src.start_full_pass()

    assert src.next().conversation_id == "c1"
