# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import orjson
from pydantic import ValidationError

from aiperf.common.enums import (
    ConversationBranchMode,
    ConversationContextMode,
    PrerequisiteKind,
)
from aiperf.common.models import DatasetMetadata, TurnPrerequisite
from aiperf.common.models.branch import ConversationBranchInfo
from aiperf.common.models.dataset_models import Conversation, ThinkTimeSpec, Turn
from aiperf.common.validators.orchestrator_v1 import validate_for_orchestrator_v1
from aiperf.config.dataset.live_tools import live_tools_config
from aiperf.dataset.loader._dag_jsonl_helpers import (
    DagLoadError,
    check_branch_duplicates,
    detect_cycles,
    format_validation_error,
    group_spawn_entries,
    normalize_fork_entry,
    validate_branch_targets_and_collect_parents,
    validate_explicit_join_at,
    validate_fork_targets_not_payload_isolated,
    validate_non_terminal_branches,
    validate_pre_session_spawns_disjoint_from_forks,
    validate_system_message_placement,
)
from aiperf.dataset.loader._delay_cap import DelayCapTracker
from aiperf.dataset.loader.agentperf import recorded_response_tokens
from aiperf.dataset.loader.base_loader import BaseFileLoader, LoaderProbeData
from aiperf.dataset.loader.dag_jsonl_media import DagMultimodalMaterializer
from aiperf.dataset.loader.dag_jsonl_models import DagConversation, DagFork, DagTurn
from aiperf.plugin.enums import DatasetSamplingStrategy

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun

__all__ = ["DagJsonlLoader", "DagLoadError"]

# ``MultiTurn`` turn keys; a file using any of them belongs to that loader.
_MULTI_TURN_MODALITY_KEYS: frozenset[str] = frozenset(
    {"text", "texts", "image", "images", "image_uuids", "audio", "audios", "video", "videos"}
)  # fmt: skip


def _is_dag_turn_probe(turn: dict[str, Any]) -> bool:
    """Return True when ``turn`` carries a DAG-specific content or branching key."""
    in_text_tokens = turn.get("in_text_tokens")
    return (
        isinstance(turn.get("messages"), list)
        or bool(isinstance(turn.get("prompt_spans"), list) and turn["prompt_spans"])
        or bool(isinstance(turn.get("media_segments"), list) and turn["media_segments"])
        or (type(in_text_tokens) is int and in_text_tokens > 0)
        or "forks" in turn
        or "spawns" in turn
    )


def _resolve_delay_cap_seconds(run: BenchmarkRun | None) -> float | None:
    """Pull ``inter_turn_delay_cap_seconds`` off the active file dataset.

    DAG loading goes through the v2 plugin contract, which passes ``run``
    (not a config object). The cap lives on the matching
    :class:`aiperf.config.dataset.config.FileDataset` entry; standalone
    construction (unit tests, offline tooling) passes ``run=None`` and
    the cap defaults to disabled.
    """
    if run is None:
        return None
    from aiperf.config.dataset import FileDataset

    for ds in run.cfg.datasets:
        if isinstance(ds, FileDataset) and ds.inter_turn_delay_cap_seconds is not None:
            return ds.inter_turn_delay_cap_seconds
    return None


class DagJsonlLoader(BaseFileLoader):
    """Plugin loader for DAG-shaped conversation JSONL files.

    One :class:`DagConversation` per line. Each turn is a :class:`DagTurn`
    carrying a ``messages`` array (or ``prompt_spans`` / ``media_segments``
    synthesized at load time) plus an explicit whitelist of
    OpenAI chat-completions fields; vendor-specific fields go in
    ``extra``. Unknown top-level keys are rejected at load time.

    Structural keys describe branching/scheduling (not sent on the wire):

    - ``forks``: FORK branches. Children inherit the parent's accumulated
      context and sticky-route to the parent's worker. Bare-string entries
      terminate the parent; object entries with ``background=True`` keep
      the parent running its remaining turns.
    - ``spawns``: SPAWN branches. Children start fresh on the parent's
      worker when its sticky entry is live (least-loaded otherwise), then
      stay pinned to that worker under their own id (no parent refcount
      bump). Bare-string auto-joins on the next turn, ``DagSpawn`` objects
      carry an explicit ``join_at``.

    Both keywords may appear on the same turn; they desugar into separate
    ``ConversationBranchInfo`` entries with distinct ``branch_id``s.

    ``messages`` is concatenated onto the session's accumulator on each turn
    (pure append). Authors should place a single ``system`` entry on the
    root/seed turn only — ``system`` entries on non-root turns are rejected
    at load time because popular chat templates (e.g. Qwen3-VL) ignore
    system messages after position 0.

    Constructor shapes:
    - Plugin contract: ``DagJsonlLoader(filename=..., run=...)``
    - Standalone: ``DagJsonlLoader(path)`` (unit tests, offline tooling).

    Standalone Python usage (offline tooling, tests)::

        >>> loader = DagJsonlLoader("tests/fixtures/dag/small.dag.jsonl")
        >>> conversations = loader.load()  # list[Conversation]
        >>> roots = loader.root_session_ids()  # set[str]; not referenced as a child

    Plugin usage (the framework calls these, not user code)::

        loader = DagJsonlLoader(filename=path, run=run)
        per_session = loader.load_dataset()  # dict[session_id, list[Conversation]]
        conversations = loader.convert_to_conversations(per_session)
    """

    def __init__(
        self,
        filename: str | Path | None = None,
        *,
        run: BenchmarkRun | None = None,
        tokenizer: Any | None = None,
        emit_media_uuid: bool = False,
        **kwargs: Any,
    ) -> None:
        if filename is None:
            raise ValueError(
                "DagJsonlLoader requires a 'filename' (or positional path); "
                "plugin callers pass filename=... + run=..., standalone "
                "callers pass the path positionally"
            )
        if run is not None:
            super().__init__(filename=str(filename), run=run, **kwargs)
            cap_seconds = _resolve_delay_cap_seconds(run)
        else:
            # Standalone path: bypass BaseFileLoader (no run available).
            self.run = None
            self.filename = str(filename)
            cap_seconds = None
        self._path = Path(filename)
        self._delay_cap_tracker = DelayCapTracker(cap_seconds=cap_seconds)
        # Renders ``prompt_spans`` / ``media_segments`` / ``media_ref`` turns;
        # authored ``messages`` without media pass through unchanged.
        self._materializer = DagMultimodalMaterializer(
            tokenizer=tokenizer, emit_media_uuid=emit_media_uuid
        )
        self._live_tools = (
            run is not None
            and live_tools_config(run.cfg.get_default_dataset()) is not None
        )
        self._conversations: dict[str, Conversation] = {}
        # Per-session, per-turn list of normalized DagFork objects. Bare-string
        # entries normalize to DagFork(child=s, background=False) at parse time.
        self._inline_forks: dict[str, list[list[DagFork]]] = {}
        # Each per-turn entry is a list of (children, join_at) groups. Bare
        # string entries collapse into a single group with ``join_at=None``;
        # explicit DagSpawn object entries become one group per entry
        # carrying the authored ``join_at``.
        self._inline_spawns: dict[str, list[list[tuple[list[str], int | None]]]] = {}
        # Per-session list of child session_ids flagged as pre-session
        # background spawns (dispatch_timing="pre"). Desugared into a
        # single SPAWN/pre branch attached to turn 0.
        self._inline_pre_session_spawns: dict[str, list[str]] = {}
        self._roots: set[str] = set()
        self._loaded: bool = False

    @classmethod
    def can_load(
        cls, data: LoaderProbeData | None = None, filename: str | Path | None = None
    ) -> bool:
        """Return True when data looks like a DAG conversation line.

        DAG lines have top-level ``session_id`` and ``turns`` where at least
        one turn carries a ``messages`` array, non-empty ``prompt_spans`` /
        ``media_segments``, positive ``in_text_tokens``, ``forks``, or
        ``spawns``, and no turn carries ``MultiTurn`` modality keys.
        """
        if data is None:
            return False
        # Auto-detection feeds arbitrary first-record shapes; guard against
        # non-dict inputs before calling ``data.get`` so the probe returns
        # False cleanly instead of AttributeError.
        if not isinstance(data, dict):
            return False
        if not isinstance(data.get("session_id"), str):
            return False
        turns = data.get("turns")
        if not isinstance(turns, list) or not turns:
            return False
        has_dag_turn = False
        for t in turns:
            if not isinstance(t, dict) or not _MULTI_TURN_MODALITY_KEYS.isdisjoint(t):
                return False
            has_dag_turn = has_dag_turn or _is_dag_turn_probe(t)
        return has_dag_turn

    @classmethod
    def get_preferred_sampling_strategy(cls) -> DatasetSamplingStrategy:
        """Return the sampling strategy this loader prefers when none is set."""
        return DatasetSamplingStrategy.RANDOM

    @classmethod
    def get_default_context_mode(cls) -> ConversationContextMode | None:
        """Return the default conversation context mode for DAG datasets."""
        return ConversationContextMode.DELTAS_WITHOUT_RESPONSES

    # --- Plugin-facing API ---------------------------------------------------

    def load_dataset(self) -> dict[str, list[Conversation]]:
        """Parse the DAG JSONL file and return session_id -> [Conversation]."""
        if not self._loaded:
            self._parse_lines()
            self._desugar_forks()
            self._resolve_and_validate()
            self._roots = self._compute_roots()
            for sid, conv in self._conversations.items():
                # Respect an author-declared context mode (e.g.
                # MESSAGE_ARRAY_WITH_RESPONSES for payload-isolated turns that
                # send each turn's authored message array as-is, with no
                # accumulation of prior turns or live responses). Default to the
                # accumulating multi-turn-chat mode when unset.
                if conv.context_mode is None:
                    conv.context_mode = ConversationContextMode.DELTAS_WITHOUT_RESPONSES
                conv.is_root = sid in self._roots
            # v1 orchestrator capability check - surface any unsupported
            # prereq/branch shapes before any credit is issued.
            validate_for_orchestrator_v1(
                DatasetMetadata(
                    conversations=[c.metadata() for c in self._conversations.values()],
                    sampling_strategy=self.get_preferred_sampling_strategy(),
                )
            )
            self._delay_cap_tracker.log_summary(logger_name=__name__)
            self._loaded = True
        return {sid: [conv] for sid, conv in self._conversations.items()}

    def convert_to_conversations(
        self, data: dict[str, list[Conversation]]
    ) -> list[Conversation]:
        """Flatten the loader's intermediate dict into a list of Conversations."""
        out: list[Conversation] = []
        for convs in data.values():
            out.extend(convs)
        return out

    # --- Standalone API ------------------------------------------------------

    def load(self) -> list[Conversation]:
        """Helper used by tests and offline tooling."""
        data = self.load_dataset()
        return self.convert_to_conversations(data)

    def root_session_ids(self) -> set[str]:
        if not self._loaded:
            self.load_dataset()
        return self._roots

    # --- Internal parsing ----------------------------------------------------

    def _parse_lines(self) -> None:
        with self._path.open("rb") as f:
            for lineno, raw in enumerate(f, start=1):
                # Tolerate a UTF-8 BOM on the first line (common from
                # Windows/Excel exports). Bare bytes everywhere else.
                if lineno == 1 and raw.startswith(b"\xef\xbb\xbf"):
                    raw = raw[3:]
                raw = raw.strip()
                if not raw:
                    continue
                self._parse_one_line(lineno, raw)
        self._materializer.warn_if_inline_payload_large()
        if not self._conversations:
            raise DagLoadError(
                f"DAG JSONL file '{self._path}' is empty (no conversations "
                "parsed); supply at least one conversation line"
            )

    def _build_think_time_spec(
        self, dag_conv: DagConversation, cap_ms: float | None
    ) -> ThinkTimeSpec | None:
        """Build the sampled think-time spec, folding the delay cap into its
        bounds. Both bounds are clamped so ``min <= max`` holds even when an
        authored bound already exceeds the cap. None when no distribution."""
        if dag_conv.think_time_sigma is None:
            return None
        spec_min = dag_conv.think_time_min_ms
        spec_max = dag_conv.think_time_max_ms
        if cap_ms is not None:
            spec_max = cap_ms if spec_max is None else min(spec_max, cap_ms)
            if spec_min is not None:
                spec_min = min(spec_min, cap_ms)
        return ThinkTimeSpec(
            sigma=dag_conv.think_time_sigma, min_ms=spec_min, max_ms=spec_max
        )

    @staticmethod
    def _build_round_plans(
        dag_conv: DagConversation,
    ) -> list[tuple[list[str], float]]:
        """Normalize both ``rounds`` forms to a per-round ``(spawns, think_ms)``
        plan. INT form re-fires the shared conversation-level ``spawns``; LIST
        form authors each round's own ``spawns`` (and optional think-time)."""
        default_think_ms = dag_conv.think_time_ms or 0.0
        if isinstance(dag_conv.rounds, list):
            return [
                (
                    list(r.spawns),
                    r.think_time_ms
                    if r.think_time_ms is not None
                    else default_think_ms,
                )
                for r in dag_conv.rounds
            ]
        return [
            (list(dag_conv.spawns), default_think_ms) for _ in range(dag_conv.rounds)
        ]

    def _parse_one_line(self, lineno: int, raw: bytes) -> None:
        prefix = f"failed to parse DAG JSONL '{self._path}'"
        try:
            obj = orjson.loads(raw)
        except orjson.JSONDecodeError as e:
            raise DagLoadError(f"{prefix} line {lineno}: invalid JSON: {e}") from e
        try:
            dag_conv = DagConversation.model_validate(obj)
        except ValidationError as e:
            raise DagLoadError(f"{prefix}: {format_validation_error(lineno, e)}") from e
        sid = dag_conv.session_id
        if sid in self._conversations:
            raise DagLoadError(f"{prefix} line {lineno}: duplicate session_id '{sid}'")
        turns: list[Turn] = []
        inline_forks_per_turn: list[list[DagFork]] = []
        inline_spawns_per_turn: list[list[tuple[list[str], int | None]]] = []
        # The configured inter-turn delay cap (``--inter-turn-delay-cap-seconds``)
        # bounds orchestrator think-time exactly as it bounds trace-replay delays.
        # Apply it at load time: fold it into the sampled distribution's clamps
        # AND onto each stamped fixed delay below, so neither a fixed nor a
        # sampled think-time can exceed the cap.
        cap_seconds = self._delay_cap_tracker.cap_seconds
        cap_ms = cap_seconds * 1000.0 if cap_seconds is not None else None
        think_time_spec = self._build_think_time_spec(dag_conv, cap_ms)
        if dag_conv.orchestrator and dag_conv.rounds is not None:
            # Gated spine: N request-free rounds. Each round-k turn spawns the
            # conversation-level ``spawns`` children with an explicit
            # ``join_at=k+1`` so the NEXT turn AND-waits (join=all) for all of
            # round k's branches before firing -- a chained conversation paced
            # by per-round waiting. Turn N is a terminal request-free gate that
            # waits on round N's branches and then completes the session. All
            # turns are ``no_request`` (the spine sends no HTTP itself).
            # Per-round think-time: the wait the coordinator applies before
            # releasing each round. It rides ONLY the N spawning turns (0..N-1) --
            # turn 0 via the normal strategy delay and turns 1..N-1 via the gated
            # ``_release_blocked_join``. The terminal gate (turn N) spawns no
            # further round, so it carries NO think-time: stamping it would delay
            # session completion by one spurious think interval per spine.
            for k, (round_spawns, round_think_ms) in enumerate(
                self._build_round_plans(dag_conv)
            ):
                # Clamp the stamped (fixed / median) think-time to the delay cap.
                capped_delay = self._delay_cap_tracker.clamp(round_think_ms)
                turns.append(Turn(no_request=True, delay=capped_delay))
                inline_forks_per_turn.append([])
                inline_spawns_per_turn.append([(round_spawns, k + 1)])
            turns.append(Turn(no_request=True))
            inline_forks_per_turn.append([])
            inline_spawns_per_turn.append([])
        elif dag_conv.orchestrator:
            # Synthesize a single no-op turn (no messages, no_request=True). Its
            # conversation-level ``spawns`` desugar into a post-timing SPAWN
            # branch via the normal ``_apply_spawns`` path (see _desugar_forks),
            # so the orchestrator re-fires on every sampled iteration.
            turns.append(Turn(no_request=True))
            inline_forks_per_turn.append([])
            inline_spawns_per_turn.append(group_spawn_entries(list(dag_conv.spawns)))
        else:
            for turn_idx, t in enumerate(dag_conv.turns):
                following = (
                    dag_conv.turns[turn_idx + 1]
                    if turn_idx + 1 < len(dag_conv.turns)
                    else None
                )
                try:
                    turns.append(
                        self._build_turn(t, following, fallback_key=f"{sid}:{turn_idx}")
                    )
                except (ValueError, RuntimeError, OSError) as e:
                    raise DagLoadError(
                        f"{prefix} line {lineno}: session '{sid}' turn {turn_idx}: "
                        f"content synthesis failed: {e}"
                    ) from e
                inline_forks_per_turn.append([normalize_fork_entry(e) for e in t.forks])
                inline_spawns_per_turn.append(group_spawn_entries(t.spawns))
        self._conversations[sid] = Conversation(
            session_id=sid,
            turns=turns,
            is_orchestrator=dag_conv.orchestrator,
            think_time=think_time_spec,
            context_mode=dag_conv.context_mode,
        )
        self._inline_forks[sid] = inline_forks_per_turn
        self._inline_spawns[sid] = inline_spawns_per_turn
        self._inline_pre_session_spawns[sid] = self._check_pre_session_duplicates(
            sid, prefix, lineno, dag_conv.pre_session_spawns
        )

    @staticmethod
    def _check_pre_session_duplicates(
        sid: str, prefix: str, lineno: int, children: list[str]
    ) -> list[str]:
        """Reject duplicate child_conversation_ids in ``pre_session_spawns``.

        Per-turn ``forks``/``spawns`` reject duplicates via
        ``check_branch_duplicates`` because the orchestrator would otherwise
        double-dispatch the same child and double-count its SPAWN_JOIN
        gate. ``pre_session_spawns`` desugars into a single SPAWN branch
        with the same dispatch semantics, so the same guarantee applies."""
        seen: set[str] = set()
        for child in children:
            if child in seen:
                raise DagLoadError(
                    f"{prefix} line {lineno}: session '{sid}' duplicate "
                    f"child_conversation_id '{child}' in pre_session_spawns"
                )
            seen.add(child)
        return list(children)

    def _build_turn(
        self, t: DagTurn, following: DagTurn | None = None, *, fallback_key: str
    ) -> Turn:
        """In live-tool mode the worker runs the tool calls whose results a turn
        carries in place of its delay, which travels on ``recorded_delay_ms``;
        a turn without ``max_tokens`` asks for as many tokens as its recorded
        response had (the assistant message that opens the following turn of
        a ``deltas_with_responses`` conversation), so a mock server spends the
        recorded generation time."""
        max_tokens = t.max_tokens
        if self._live_tools and max_tokens is None and following is not None:
            first = following.messages[0] if following.messages else {}
            if first.get("role") == "assistant":
                max_tokens = recorded_response_tokens(first)
        return Turn(
            raw_messages=self._materializer.materialize_turn_messages(
                t, fallback_key=fallback_key
            ),
            raw_tools=list(t.tools) if t.tools is not None else None,
            model=t.model,
            max_tokens=max_tokens,
            extra_body=dict(t.extra) if t.extra is not None else None,
            delay=None if self._live_tools else self._delay_cap_tracker.clamp(t.delay),
            recorded_delay_ms=t.delay if self._live_tools else None,
            timestamp=t.timestamp,
        )

    def _desugar_forks(self) -> None:
        for sid in self._conversations:
            conv = self._conversations[sid]
            fork_per_turn = self._inline_forks.get(sid, [])
            spawn_per_turn = self._inline_spawns.get(sid, [])
            num_turns = len(conv.turns)
            self._apply_pre_session_spawns(sid, conv)
            for idx in range(num_turns):
                forks = fork_per_turn[idx] if idx < len(fork_per_turn) else []
                spawn_groups = spawn_per_turn[idx] if idx < len(spawn_per_turn) else []
                if not forks and not spawn_groups:
                    continue
                # Partition by background flag — FG and BG forks emit
                # separate ConversationBranchInfo entries (different parent-
                # termination semantics, so they need distinct branch_ids).
                fg_forks = [f for f in forks if not f.background]
                bg_forks = [f for f in forks if f.background]
                check_branch_duplicates(sid, idx, forks, spawn_groups)
                # Suffix branch_ids when multiple branches need to coexist
                # on this turn: fork+spawn coexistence OR FG+BG fork
                # coexistence.
                multiple_fork_classes = bool(fg_forks) and bool(bg_forks)
                mixed = (bool(fg_forks) or bool(bg_forks)) and bool(spawn_groups)
                fork_disambiguate = mixed or multiple_fork_classes
                if fg_forks:
                    self._apply_forks(
                        sid,
                        conv,
                        idx,
                        forks=fg_forks,
                        background=False,
                        disambiguate=fork_disambiguate,
                    )
                if bg_forks:
                    self._apply_forks(
                        sid,
                        conv,
                        idx,
                        forks=bg_forks,
                        background=True,
                        disambiguate=fork_disambiguate,
                    )
                if spawn_groups:
                    self._apply_spawns(
                        sid,
                        conv,
                        idx,
                        spawn_groups=spawn_groups,
                        mixed=mixed,
                        num_turns=num_turns,
                    )

    def _apply_pre_session_spawns(self, sid: str, conv: Conversation) -> None:
        """Emit a pre-session SPAWN branch on turn 0 if any are declared.

        Done BEFORE the per-turn loop so its branch_id is stable and doesn't
        collide with per-turn spawn suffixes.
        """
        pre_session_children = self._inline_pre_session_spawns.get(sid, [])
        if not pre_session_children:
            return
        branch_id = f"{sid}:pre"
        conv.branches.append(
            ConversationBranchInfo(
                branch_id=branch_id,
                child_conversation_ids=list(pre_session_children),
                mode=ConversationBranchMode.SPAWN,
                dispatch_timing="pre",
            )
        )
        # Orchestrator conversations have no turns; the pre-session branch lives at
        # the conversation level only. Non-orchestrators still record turn-0 membership
        # so the validator/dispatch turn-0 checks keep working.
        if conv.turns:
            conv.turns[0].branch_ids.append(branch_id)

    def _apply_forks(
        self,
        sid: str,
        conv: Conversation,
        idx: int,
        *,
        forks: list[DagFork],
        background: bool,
        disambiguate: bool,
    ) -> None:
        # ``:fork``/``:bg_fork`` mirrors ``:spawn``/``:spawn<N>`` from
        # ``_apply_spawns``: distinct branch_ids when multiple branches
        # coexist on one turn.
        if disambiguate:
            branch_id = f"{sid}:{idx}:{'bg_fork' if background else 'fork'}"
        else:
            branch_id = f"{sid}:{idx}"
        conv.branches.append(
            ConversationBranchInfo(
                branch_id=branch_id,
                child_conversation_ids=[f.child for f in forks],
                mode=ConversationBranchMode.FORK,
                is_background=background,
            )
        )
        conv.turns[idx].branch_ids.append(branch_id)

    def _apply_spawns(
        self,
        sid: str,
        conv: Conversation,
        idx: int,
        *,
        spawn_groups: list[tuple[list[str], int | None]],
        mixed: bool,
        num_turns: int,
    ) -> None:
        # Multiple spawn groups on one turn get suffixed branch ids
        # (:spawn, :spawn2, ...) so they resolve distinctly.
        for group_idx, (children, join_at) in enumerate(spawn_groups):
            if not children:
                continue
            if mixed or len(spawn_groups) > 1:
                suffix = "spawn" if group_idx == 0 else f"spawn{group_idx}"
                branch_id = f"{sid}:{idx}:{suffix}"
            else:
                branch_id = f"{sid}:{idx}"
            # Determine join_at: explicit author value if provided, else
            # default to idx+1 (auto-join on the next turn).
            effective_join_at = join_at if join_at is not None else idx + 1
            # Terminal SPAWN: no legal join target exists. Author must
            # explicitly supply a join_at strictly inside the conversation —
            # otherwise the spawn is fire-and-forget within the post-session
            # window.
            is_terminal_spawn = effective_join_at >= num_turns
            if join_at is not None:
                validate_explicit_join_at(sid, idx, join_at, num_turns)
            conv.branches.append(
                ConversationBranchInfo(
                    branch_id=branch_id,
                    child_conversation_ids=list(children),
                    mode=ConversationBranchMode.SPAWN,
                )
            )
            conv.turns[idx].branch_ids.append(branch_id)
            # Implicit SPAWN_JOIN on the resolved join turn. Terminal spawns
            # get no prereq (fire-and-forget on the last turn).
            if not is_terminal_spawn:
                conv.turns[effective_join_at].prerequisites.append(
                    TurnPrerequisite(
                        kind=PrerequisiteKind.SPAWN_JOIN,
                        branch_id=branch_id,
                    )
                )

    def _resolve_and_validate(self) -> None:
        all_ids = set(self._conversations.keys())
        parent_of = validate_branch_targets_and_collect_parents(
            self._conversations, all_ids
        )
        validate_non_terminal_branches(self._conversations)
        validate_pre_session_spawns_disjoint_from_forks(
            self._inline_pre_session_spawns, parent_of
        )
        validate_system_message_placement(self._conversations, parent_of)
        validate_fork_targets_not_payload_isolated(self._conversations)
        self._stamp_topology(parent_of)

    def _stamp_topology(self, parent_of: dict[str, tuple[str, int]]) -> None:
        """Stamp parent_conversation_id, run cycle detection, then walk
        agent_depth iteratively. FORK children inherit parent_depth + 1; SPAWN
        children remain at depth 0 (fresh root-like context) per the DAG spec."""
        for child_sid, (parent_sid, _turn_idx) in parent_of.items():
            child = self._conversations.get(child_sid)
            if child is None:
                continue
            child.parent_conversation_id = parent_sid
        # Detect cycles BEFORE the depth walk — the iterative depth update
        # cannot terminate on cyclic input.
        self._detect_cycles()
        # Compute agent_depth iteratively: parent_depth + 1 for FORK children.
        # Acyclic by construction now (cycle check above raises first).
        depth_changed = True
        while depth_changed:
            depth_changed = False
            for child_sid, (parent_sid, _turn_idx) in parent_of.items():
                child = self._conversations.get(child_sid)
                parent = self._conversations.get(parent_sid)
                if child is None or parent is None:
                    continue
                new_depth = parent.agent_depth + 1
                if child.agent_depth < new_depth:
                    child.agent_depth = new_depth
                    depth_changed = True

    def _detect_cycles(self) -> None:
        detect_cycles(self._conversations)

    def _compute_roots(self) -> set[str]:
        referenced: set[str] = set()
        for c in self._conversations.values():
            for sp in c.branches:
                referenced.update(sp.child_conversation_ids)
        return set(self._conversations.keys()) - referenced
