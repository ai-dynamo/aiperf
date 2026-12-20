# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from aiperf.common.enums import ConversationContextMode
from aiperf.dataset.loader.base_trace_loader import BaseTraceDatasetLoader
from aiperf.dataset.loader.models import BailianTrace


class BailianTraceDatasetLoader(BaseTraceDatasetLoader[BailianTrace]):
    """A dataset loader for Alibaba Bailian trace data.

    See https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon

    Loads Bailian trace data from a JSONL file and converts it into
    conversations for the dataset manager. Multi-turn conversations are
    linked via `chat_id` / `parent_chat_id` (`-1` = root) and
    ordered by `turn`.

    Timestamps are **seconds since request arrival** and are converted to
    **milliseconds** internally.

    Every row is a self-contained request: a follow-up's `input_length` and
    `hash_ids` describe the whole request the service received, history
    included, so sessions replay in `MESSAGE_ARRAY_WITH_RESPONSES` mode and
    each turn is sent as its own generated prompt.

    The 16-token SipHash block size is declared in `plugins.yaml` metadata
    and applied automatically—no need to pass `--isl-block-size`.

    Example JSONL entry::

        {"chat_id": 159, "parent_chat_id": -1, "timestamp": 61.114,
         "input_length": 521, "output_length": 132, "type": "text",
         "turn": 1, "hash_ids": [1089, 1090, 1091, 6326, 13148]}
    """

    @classmethod
    def can_load(
        cls, data: dict[str, Any] | None = None, filename: str | Path | None = None
    ) -> bool:
        """Check if this loader can handle the given data format.

        Detects Bailian traces by the presence of `chat_id`,
        `parent_chat_id`, and `turn` fields.
        """
        if data is None:
            return False

        try:
            BailianTrace.model_validate(data)
            return True
        except ValidationError:
            return False

    # ------------------------------------------------------------------
    # Template-method hooks (see BaseTraceDatasetLoader.load_dataset)
    # ------------------------------------------------------------------

    def load_dataset(self) -> dict[str, list[BailianTrace]]:
        self._parent_by_id: dict[int, int] = {}
        try:
            return super().load_dataset()
        finally:
            self._parent_by_id.clear()

    def _parse_trace(self, record: dict) -> BailianTrace:
        return BailianTrace.model_validate(record)

    def _preprocess_trace(self, trace: BailianTrace) -> None:
        """Record ancestry before filtering and convert seconds to milliseconds."""
        self._parent_by_id[trace.chat_id] = trace.parent_chat_id
        trace.timestamp = trace.timestamp * 1000.0

    def _group_traces(self, items: list[BailianTrace]) -> dict[str, list[BailianTrace]]:
        sessions = self._group_into_sessions(items)
        # Release the full trace's links before synthesizing the retained rows.
        self._parent_by_id.clear()
        return sessions

    def _infer_context_mode(
        self, traces: list[BailianTrace]
    ) -> ConversationContextMode | None:
        """Bailian rows already carry their full context.

        A follow-up's `input_length` is the history the service retained plus
        the new text, and its `hash_ids` cover that whole span.
        Accumulating prior turns and live responses in front of it (the
        `DELTAS_WITHOUT_RESPONSES` default) would send roughly twice the
        recorded tokens at turn 2 and more at each later turn.
        """
        return ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES

    def _group_into_sessions(
        self, items: list[BailianTrace]
    ) -> dict[str, list[BailianTrace]]:
        """Group flat trace entries into sessions using parent-child links.

        Follows `chat_id` → `parent_chat_id` links with path compression to find
        session roots, then groups entries by root and sorts each session by
        `turn`.  Root requests have `parent_chat_id == -1`.
        """
        if not items:
            return {}

        # A retained turn may reach its root through several excluded turns.
        parent_by_id = self._parent_by_id

        # Find root chat_id for each entry by walking parent links
        root_cache: dict[int, int] = {}

        def find_root(chat_id: int) -> int:
            # Siblings can share a long chain of filtered ancestors. Stop
            # at the first resolved ancestor, even if it was filtered out.
            path: set[int] = set()
            current = chat_id
            while current not in root_cache and current not in path:
                path.add(current)
                parent = parent_by_id[current]
                if parent == -1 or parent not in parent_by_id:
                    break
                current = parent

            root = root_cache.get(current, current)
            for node in path:
                root_cache[node] = root
            return root

        groups: dict[str, list[BailianTrace]] = defaultdict(list)
        for trace in items:
            root = find_root(trace.chat_id)
            session_id = str(root)
            groups[session_id].append(trace)

        # Sort each session by turn number
        for traces in groups.values():
            traces.sort(key=lambda t: t.turn)

        return dict(groups)

    # ------------------------------------------------------------------
    # Synthesis hooks
    # ------------------------------------------------------------------

    _BAILIAN_ONLY_FIELDS = frozenset(
        {
            "chat_id",
            "parent_chat_id",
            "request_type",
            "turn",
        }
    )

    def _synthesis_exclude_fields(self) -> frozenset[str]:
        return self._BAILIAN_ONLY_FIELDS

    def _synthesis_dump_kwargs(self) -> dict[str, Any]:
        return {"by_alias": True}

    def _reconstruct_traces(
        self, originals: list[BailianTrace], synth_dicts: list[dict[str, Any]]
    ) -> list[BailianTrace]:
        result: list[BailianTrace] = []
        for i, synth_dict in enumerate(synth_dicts):
            original = originals[i] if i < len(originals) else originals[-1]
            result.append(
                BailianTrace(
                    chat_id=original.chat_id,
                    parent_chat_id=original.parent_chat_id,
                    timestamp=synth_dict.get("timestamp", original.timestamp),
                    input_length=synth_dict["input_length"],
                    output_length=synth_dict["output_length"],
                    request_type=original.request_type,
                    turn=original.turn,
                    hash_ids=synth_dict.get("hash_ids", original.hash_ids),
                )
            )
        return result
