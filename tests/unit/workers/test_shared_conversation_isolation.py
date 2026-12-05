# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sessions that share one decoded ``Conversation`` keep their cache-bust edits private."""

from __future__ import annotations

from aiperf.common.enums import (
    CacheBustTarget,
    ConversationContextMode,
    CreditPhase,
)
from aiperf.common.models.dataset_models import Conversation, Image, Text, Turn
from aiperf.credit.structs import Credit
from aiperf.timing.strategies.cache_bust import build_cache_bust_marker
from aiperf.workers.session_manager import UserSession, _private_turn
from aiperf.workers.worker import _apply_cache_bust


def _conversation() -> Conversation:
    return Conversation(
        session_id="traj-0",
        turns=[
            Turn(
                role="user",
                raw_messages=[
                    {"role": "system", "content": "You are an agent."},
                    {"role": "user", "content": "Open the settings."},
                ],
                images=[Image(contents=["data:image/png;base64,QUFB"], uuids=["img1"])],
            )
        ],
    )


def _credit(marker: str, x_correlation_id: str) -> Credit:
    return Credit(
        id=0,
        phase=CreditPhase.PROFILING,
        conversation_id="traj-0",
        x_correlation_id=x_correlation_id,
        turn_index=0,
        num_turns=1,
        issued_at_ns=0,
        cache_bust_marker=marker,
        cache_bust_target=CacheBustTarget.SYSTEM_SUFFIX,
    )


def _marker(recycle_pass: int) -> str:
    marker = build_cache_bust_marker(
        "bench", recycle_pass, 0, "traj-0", target=CacheBustTarget.SYSTEM_SUFFIX
    )
    assert marker is not None
    return marker


def test_sessions_sharing_a_conversation_keep_cache_bust_edits_private() -> None:
    shared = _conversation()
    sessions = [
        UserSession(x_correlation_id=f"x{i}", num_turns=1, conversation=shared)
        for i in range(2)
    ]
    markers = [_marker(recycle_pass) for recycle_pass in range(2)]

    for session, marker in zip(sessions, markers, strict=True):
        session.advance_turn(0)
        _apply_cache_bust(
            session, _credit(marker, session.x_correlation_id), None, media_uuids=True
        )

    uuids = [s.turn_list[0].images[0].uuids[0] for s in sessions]
    systems = [(s.turn_list[0].raw_messages or [{}])[0]["content"] for s in sessions]
    # Each session's media uuid carries exactly its own digest, and they differ.
    assert uuids[0] != uuids[1]
    assert all(u.count("-") == 1 and u.startswith("img1-") for u in uuids)
    # Each session's system message carries only its own marker.
    for system, own, other in (
        (systems[0], markers[0], markers[1]),
        (systems[1], markers[1], markers[0]),
    ):
        assert own in system and other not in system
    # The shared dataset turn is untouched.
    source = shared.turns[0]
    assert source.images[0].uuids == ["img1"]
    assert (source.raw_messages or [{}])[0]["content"] == "You are an agent."


def test_private_turn_owns_every_container_the_cache_bust_paths_edit() -> None:
    turn = Turn(
        role="user",
        raw_messages=[{"role": "user", "content": "Open the settings."}],
        raw_system=[{"type": "text", "text": "You are an agent."}],
        texts=[Text(contents=["Open the settings."])],
        images=[Image(contents=["data:image/png;base64,QUFB"], uuids=["img1"])],
    )

    private = _private_turn(turn)

    assert private == turn
    assert private.raw_messages is not turn.raw_messages
    assert private.raw_system is not turn.raw_system
    assert private.texts[0].contents is not turn.texts[0].contents
    assert private.images is not turn.images


def test_seeded_turns_are_private_copies() -> None:
    shared = Conversation(
        session_id="traj-0",
        turns=[
            Turn(role="user", raw_messages=[{"role": "user", "content": f"turn {i}"}])
            for i in range(3)
        ],
    )
    session = UserSession(
        x_correlation_id="x0",
        num_turns=3,
        conversation=shared,
        context_mode=ConversationContextMode.DELTAS_WITH_RESPONSES,
    )

    # Skipping ahead seeds the untraversed turns 0 and 1.
    session.advance_turn(2)

    assert session.turn_list == shared.turns
    for private, source in zip(session.turn_list, shared.turns, strict=True):
        assert private.raw_messages is not source.raw_messages
