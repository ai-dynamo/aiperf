# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AgentPerf trajectory loader: recorded coding-agent sessions, one request per row.

Each JSONL row is one complete chat request of a recorded agent session::

    {"conversation_id": "...", "conversation_idx": 3, "messages": [...],
     "tools": [...], "tool_call_delay_ms": 1185}

Rows sharing a ``conversation_id`` form one session, ordered by
``conversation_idx``. Each turn is sent as recorded (the next request carries
the recorded assistant reply and tool results, not the live model's), and a
row's ``tool_call_delay_ms`` is the time the agent spent running the tools
whose results that row carries, so it is waited before the row is sent. The
first row of a session carries no tool results and has delay 0.

Each turn asks for as many tokens as the recorded response to it had, at four
characters a token over its content, reasoning and tool-call arguments (the
response is the assistant message that follows the row's messages in the next
row). A session's last row has no recorded response and keeps no limit.

In live-tool mode (``live_tools`` on the dataset) the delays are not waited:
the worker runs those tool calls in a sandbox instead, and the recorded delay
travels on ``Turn.recorded_delay_ms`` for the records.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from aiperf.common.enums import ConversationContextMode
from aiperf.common.exceptions import DatasetLoaderError
from aiperf.common.models import Conversation, Turn
from aiperf.config.dataset.live_tools import live_tools_config
from aiperf.dataset.loader.base_loader import BaseFileLoader, LoaderProbeData

SOURCE_KIND = "agentperf"


class AgentPerfTrajectoryLoader(BaseFileLoader):
    """Replay AgentPerf trajectories (the AgentPerf v2 coding-agent dataset).

    Selected by name only: the rows are also valid Mooncake rows, so claiming
    them would make every such file ambiguous to auto-detection.
    """

    @classmethod
    def can_load(
        cls, data: LoaderProbeData | None = None, filename: str | Path | None = None
    ) -> bool:
        return False

    @classmethod
    def get_default_context_mode(cls) -> ConversationContextMode | None:
        return ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES

    def load_dataset(self) -> dict[str, list[dict[str, Any]]]:
        """Group rows by conversation, each ordered by ``conversation_idx``."""
        sessions: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for number, row in enumerate(self._iter_record_dicts(), start=1):
            _check_row(number, row)
            sessions[row["conversation_id"]].append(row)
        for conversation_id, rows in sessions.items():
            rows.sort(key=lambda row: row["conversation_idx"])
            indexes = [row["conversation_idx"] for row in rows]
            if len(set(indexes)) != len(indexes):
                raise DatasetLoaderError(
                    f"conversation {conversation_id!r}: duplicate conversation_idx"
                )
        self.info(
            f"Loaded {len(sessions)} AgentPerf sessions "
            f"({sum(len(rows) for rows in sessions.values())} requests)"
        )
        return dict(sessions)

    def convert_to_conversations(
        self, data: dict[str, list[dict[str, Any]]]
    ) -> list[Conversation]:
        live = live_tools_config(self.run.cfg.get_default_dataset()) is not None
        conversations = []
        for conversation_id, rows in data.items():
            turns = []
            for i, row in enumerate(rows):
                recorded = float(row.get("tool_call_delay_ms") or 0)
                turns.append(
                    Turn(
                        raw_messages=row["messages"],
                        raw_tools=row.get("tools") or None,
                        max_tokens=_recorded_output_tokens(row, rows[i + 1])
                        if i + 1 < len(rows)
                        else None,
                        delay=None if live else recorded,
                        recorded_delay_ms=recorded,
                        source_trace_id=conversation_id,
                        source_outer_idx=row["conversation_idx"],
                        source_kind=SOURCE_KIND,
                    )
                )
            conversations.append(
                Conversation(
                    session_id=conversation_id,
                    turns=turns,
                    context_mode=ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES,
                )
            )
        return conversations


def _recorded_output_tokens(
    row: dict[str, Any], following: dict[str, Any]
) -> int | None:
    """Tokens of the recorded response to ``row``: the assistant message the
    next row carries right after ``row``'s messages."""
    messages = following["messages"]
    position = len(row["messages"])
    if position >= len(messages) or messages[position].get("role") != "assistant":
        return None
    return recorded_response_tokens(messages[position])


def recorded_response_tokens(response: dict[str, Any]) -> int:
    """Tokens of a recorded assistant message, at four characters a token over
    its content, reasoning and tool-call arguments."""
    chars = _text_length(response.get("content")) + _text_length(
        response.get("reasoning_content")
    )
    for call in response.get("tool_calls") or []:
        arguments = (call.get("function") or {}).get("arguments") or ""
        chars += len(arguments if isinstance(arguments, str) else str(arguments))
    return max(1, round(chars / 4))


def _text_length(content: object) -> int:
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(
            len(part.get("text") or "") for part in content if isinstance(part, dict)
        )
    return 0


def _check_row(number: int, row: object) -> None:
    where = f"agentperf row {number}"
    if not isinstance(row, dict):
        raise DatasetLoaderError(f"{where}: not a JSON object")
    if not isinstance(row.get("conversation_id"), str):
        raise DatasetLoaderError(f"{where}: conversation_id must be a string")
    index = row.get("conversation_idx")
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise DatasetLoaderError(f"{where}: conversation_idx must be an integer >= 0")
    if not isinstance(row.get("messages"), list) or not row["messages"]:
        raise DatasetLoaderError(f"{where}: messages must be a non-empty list")
    delay = row.get("tool_call_delay_ms") or 0
    if not isinstance(delay, int | float) or isinstance(delay, bool) or delay < 0:
        raise DatasetLoaderError(f"{where}: tool_call_delay_ms must be a number >= 0")
    if "system_prompt" in row:
        raise DatasetLoaderError(
            f"{where}: a separate system_prompt is not supported; put it in messages"
        )
