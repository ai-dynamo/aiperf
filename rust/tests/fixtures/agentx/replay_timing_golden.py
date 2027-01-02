# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate ``replay_timing_golden.json`` from the pinned Python AIPerf revisions.

The golden pins AgentX replay-TIMING behavior by driving the REAL
Python AIPerf functions — never a re-implementation. Two pins are recorded:

- ``62510dc2b2d86a2d7a07be1a4eacdefb03369f89`` (ai-dynamo/aiperf): the
  pinned Python AIPerf revision.
- ``e4bb2f835ffedbbe6b76252ea5c93caec68c5faf`` (SemiAnalysisAI/aiperf tag
  agentx-v1.0.12): the AgentX harness comparison target at capture time. The
  AgentX 1.1 line (SemiAnalysisAI/aiperf ``sync/agentx-v1.1``, tip
  ``0ed3616c``) is newer; this golden is revision-bound evidence against the
  agentx-v1.0.12 pin, not proof of 1.1 parity.

The two pins are different AgentX generations. Where they agree, the fixture
carries one ``expected`` value and the native parity test asserts equality.
Where they deliberately differ, the fixture carries BOTH pins' real outputs
(``expected_625`` / ``expected_e4bb``) and the test asserts native matches the
harness lineage (e4bb) while the 62510dc2b value remains recorded. Each
divergence is noted per section; the golden records the parity evidence and
does not settle those dispositions. Sections:

- ``end_to_start_delay_ms`` / ``api_time_ms`` / ``clamp_delay_ms``: per-turn
  inter-turn delay computation (both pins identical; ``_delay_cap.py`` is
  byte-identical between them).
- ``delay_cap_tracker_*``: the authored ``--inter-turn-delay-cap-seconds``
  clamp counters. Native has the clamp but no counter/log-summary equivalent
  (the Python AIPerf counter is a log-only surface).
- ``idle_gap_warp``: the 62510dc2b load-time per-trace idle-gap warp.
  The harness lineage (upstream commit 80662af4f5) replaces it with a runtime
  per-tree PROFILING idle watchdog; native follows the harness lineage.
- ``capped_warmup_lead_ms``: warmup lead clamping. The FUNCTION shape
  (``min(lead, cap)``) is identical on both pins and natively; the CAP SOURCE
  differs: 62510dc2b binds the trace idle cap (``_phase_offset_cap_ms``), the
  harness lineage and native bind the system idle cap. The
  cases feed each pin its own cap source so both real outputs are recorded.
- ``leading_idle_shift_ms`` (62510dc2b only) vs ``profiling_phase_t0_offset``
  (e4bb only): 62510dc2b preserves recorded profiling offsets, shifting
  uniformly only when the leading idle exceeds the trace cap; the harness
  lineage subtracts the phase-wide minimum so the earliest stream fires at
  phase zero. Native implements the harness semantics
  (crates/workloads/src/agentx/trajectory_source.rs::profiling_dispatch_delays_ms,
  ported from ed057829).
- ``handoff_base_delay_ms`` / ``handoff_residual_or_offset``: warmup->profiling
  handoff timing under an interrupted (drained) warmup. The base end-to-start
  fallback chain is identical on both pins and natively
  (crates/workloads/src/agentx/handoff.rs::base_delay_ms). The resume OFFSET diverges:
  62510dc2b subtracts warmup-drain wall time and clamps with the trace cap
  (``_handoff_residual_delay_ms``); the harness lineage and native anchor on
  the tree replay origin ``max(0, next_ts - t*)`` with the same fallback
  (``_handoff_replay_offset_ms`` == native ``origin_anchored_offset_ms``).

Non-finite floats are encoded as the strings "NaN" / "Infinity" / "-Infinity";
JSON null encodes Python None.

Regenerate (needs both Python AIPerf checkouts and their dependencies; the two
checkouts share one venv because their dependency sets are compatible)::

    git clone --no-checkout https://github.com/ai-dynamo/aiperf /tmp/ora-625
    git -C /tmp/ora-625 checkout 62510dc2b2d86a2d7a07be1a4eacdefb03369f89
    uv venv /tmp/ora-625/.venv --python 3.12
    uv pip install --python /tmp/ora-625/.venv/bin/python -e /tmp/ora-625
    git clone --no-checkout https://github.com/SemiAnalysisAI/aiperf /tmp/ora-e4bb
    git -C /tmp/ora-e4bb checkout e4bb2f835ffedbbe6b76252ea5c93caec68c5faf
    /tmp/ora-625/.venv/bin/python -I tests/fixtures/agentx/replay_timing_golden.py \
        /tmp/ora-625 /tmp/ora-e4bb > tests/fixtures/agentx/replay_timing_golden.json
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

PIN_625 = "62510dc2b2d86a2d7a07be1a4eacdefb03369f89"
PIN_E4BB = "e4bb2f835ffedbbe6b76252ea5c93caec68c5faf"

# SHA-256 of the exact e4bb source files this generator probes, recorded when
# the harness-lineage source was captured (agentx-v1.0.12). The e4bb copy may
# arrive as a bare source tree without git metadata, so identity is pinned by
# content hash instead of rev-parse. `_delay_cap.py` is byte-identical to the
# 62510dc2b copy by the same hash. The manifest covers the executed probe
# closure, including the transitive ones: `agentic_replay.py` imports
# `_as_timestamp_ms` from `trajectory_source.py` (line 79/84) and the probed
# handoff calculations route through it — an unhashed mutable helper there
# moves the recorded outputs without any custody failure.
E4BB_FILE_SHA256 = {
    "src/aiperf/timing/strategies/agentic_replay.py": "fee27358640d2e56bafd79f6c59770206c27d0c6663471ffc583642173c36d6b",
    "src/aiperf/dataset/loader/weka_trace.py": "f32aa1a823203ec006d63a4d6508fedd3bc1bd886e233127cca9b4b29f9db6ef",
    "src/aiperf/dataset/loader/_delay_cap.py": "514fabccee7521d8f09455ad5a1c91cf277421804e19628f92ca257d57a57400",
    "src/aiperf/timing/branch_orchestrator.py": "3c256c2383ce887b785ea4fd5efa2ff1bb325fe9143b3e189aa7c5889b80e4f2",
    "src/aiperf/timing/trajectory_source.py": "5e30c06ed02ab4e373ca0e9fa2a262e226b58de72c2b60e5a094a4e98c27a26b",
}

# SHA-256 of the exact 62510dc2b source files this generator probes, recorded
# against the verified-clean pinned checkout (rev-parse +
# `git status --porcelain` at capture time). Content hashes travel with bare
# copies where the gitdir pointer does not.
C625_FILE_SHA256 = {
    "src/aiperf/dataset/loader/weka_trace.py": "938d07c3180a5943d93416d7241b11a95f1c1e785cdb955e2098d302db76a235",
    "src/aiperf/dataset/loader/_delay_cap.py": "514fabccee7521d8f09455ad5a1c91cf277421804e19628f92ca257d57a57400",
    "src/aiperf/timing/strategies/agentic_replay.py": "dfed34b23b6636d592d2ed546212454076a177e429ea9a3f9e72cda323217803",
    "src/aiperf/timing/trajectory_source.py": "46b3de73f682903eba71b1827c3b951be457f6375926fbdf14907157c1ff3a3b",
}


def verify_hashes(path: Path, manifest: dict, label: str) -> None:
    import hashlib

    for rel, want in manifest.items():
        target = path / rel
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{label} content mismatch: {rel} sha256 {got} != {want}")


def verify_e4bb_content(path: Path) -> None:
    verify_hashes(path, E4BB_FILE_SHA256, "e4bb")


def encode(value):
    """JSON-safe encoding: NaN/Inf as strings, None passes through."""
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
    return value


def decode(value):
    """Inverse of encode for generator-internal inputs."""
    return {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}.get(
        value, value
    )


def verify_checkout(path: Path, expected: str) -> str:
    """Pin the 62510dc2b checkout by content hash; when the copy carries git
    metadata (a `.git` directory or a linked worktree's gitdir file), also by
    rev-parse and a clean `git status --porcelain`.

    Custody fails closed: with metadata present BOTH git commands must
    succeed — rev-parse proves which commit HEAD names, porcelain proves the
    working tree matches it — and any git error (for example a broken index
    via GIT_INDEX_FILE, which makes `git status` exit 128 with empty stdout)
    is a custody failure, not a skip. A copy with no `.git` at all is a
    metadata-free bare copy whose custody is the content hashes above."""
    verify_hashes(path, C625_FILE_SHA256, "625")
    if not (path / ".git").exists():
        return expected
    head = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    if head.returncode != 0:
        raise SystemExit(
            f"Python AIPerf checkout at {path} carries git metadata but "
            "rev-parse failed: "
            f"{head.stderr.strip()}"
        )
    pin = head.stdout.strip()
    if pin != expected:
        raise SystemExit(f"Python AIPerf pin mismatch at {path}: {pin} != {expected}")
    status = subprocess.run(
        ["git", "-C", str(path), "status", "--porcelain"],
        capture_output=True,
        text=True,
    )
    if status.returncode != 0:
        raise SystemExit(
            f"Python AIPerf checkout at {path} carries git metadata but status failed: "
            f"{status.stderr.strip()}"
        )
    if status.stdout.strip():
        raise SystemExit(
            f"Python AIPerf checkout at {path} is not clean:\n{status.stdout.strip()}"
        )
    return expected


# ---------------------------------------------------------------------------
# Shared vector tables (driven against whichever pin imported this module)
# ---------------------------------------------------------------------------

E2S_CASES = [
    # (start_to_start_ms, prev_api_seconds)
    (1000.0, 0.1),  # ordinary: idle gap after server time
    (1000.0, 1.0),  # exact: request started as predecessor ended
    (800.0, 1.0),  # recorded overlap -> floor 0
    (1000.0, None),  # missing api -> subtract 0
    (1000.0, "NaN"),  # non-finite api -> subtract 0
    (1000.0, "Infinity"),
    (None, 0.1),  # no prior turn -> None
    (0.0, 0.0),  # simultaneous zero-duration
    (-50.0, None),  # negative gap -> floor 0
    (1000.0, -0.5),  # recorded NEGATIVE api inflates the delay (quirk parity)
]

API_CASES = [None, "NaN", "Infinity", "-Infinity", -0.5, 0.0, 0.1234, 2.5]

CLAMP_CASES = [
    # (delay_ms, cap_seconds)
    (5000.0, 2.0),  # over cap -> cap
    (1500.0, 2.0),  # under cap -> unchanged
    (2000.0, 2.0),  # exactly at cap -> unchanged
    (5000.0, None),  # no cap -> unchanged
    ("NaN", 2.0),  # non-finite -> None
    ("Infinity", None),
    ("-Infinity", 2.0),
    (-5.0, 2.0),  # negative passes through the clamp unchanged
    (5000.0, 0.0),  # zero cap clamps everything positive to 0
]

WARMUP_LEAD_CASES = [5000.0, 15_000.0, 20_000.0, 0.0]

# Handoff base-delay cases: (name, next_delay_ms, turns[(ts, api)], turn_index,
# raise_on_next). Shared by both pins; e4bb turns additionally carry delay_ms
# equal to the NEXT case input's recorded delay where the fallback needs it.
HANDOFF_TURNS = [(1000.0, 200.0), (3000.0, 100.0)]


def probe_loader_functions(weka_trace, delay_cap):
    """The pin-identical loader primitives."""
    out = {}
    out["end_to_start_delay_ms"] = [
        {
            "start_to_start_ms": encode(s2s),
            "prev_api_seconds": encode(api),
            "expected": encode(
                weka_trace._end_to_start_delay_ms(
                    s2s, decode(api) if isinstance(api, str) else api
                )
            ),
        }
        for s2s, api in E2S_CASES
    ]
    out["api_time_ms"] = [
        {
            "api_time_seconds": encode(a),
            "expected": encode(
                weka_trace._api_time_ms(decode(a) if isinstance(a, str) else a)
            ),
        }
        for a in API_CASES
    ]
    out["clamp_delay_ms"] = [
        {
            "delay_ms": encode(d),
            "cap_seconds": cap,
            "weka_trace_expected": encode(weka_trace._clamp_delay_ms(dr, cap)),
            "delay_cap_expected": encode(delay_cap.clamp_inter_turn_delay_ms(dr, cap)),
        }
        for (d, cap), dr in zip(
            CLAMP_CASES,
            [decode(d) if isinstance(d, str) else d for d, _ in CLAMP_CASES],
            strict=True,
        )
    ]
    return out


def probe_handoff_base(strategy_cls, make_source, cap_ms=None):
    """Drive one pin's handoff base-delay chain through a bound instance."""
    cases = []

    def run(name, next_delay_ms, turns, turn_index, raise_on_next=False):
        strategy = object.__new__(strategy_cls)
        strategy._phase_offset_cap_ms = cap_ms
        strategy._handoff_returned_at_ns = {}
        strategy.conversation_source = make_source(next_delay_ms, turns, raise_on_next)
        credit = SimpleNamespace(
            turn_index=turn_index, conversation_id="conv", x_correlation_id="corr"
        )
        return {
            "name": name,
            "next_delay_ms": encode(next_delay_ms),
            "turns": [
                {"timestamp_ms": encode(t[0]), "api_time_ms": encode(t[1])}
                for t in turns
            ],
            "turn_index": turn_index,
            "expected_base_delay_ms": strategy._handoff_base_delay_ms(credit),
        }

    cases.append(run("recorded_delay_wins", 500.0, HANDOFF_TURNS, 0))
    cases.append(run("negative_delay_floored", -50.0, HANDOFF_TURNS, 0))
    cases.append(run("nan_delay_falls_back", math.nan, HANDOFF_TURNS, 0))
    cases.append(run("timestamp_fallback", None, HANDOFF_TURNS, 0))
    cases.append(
        run("fallback_overlap_floor", None, [(1000.0, 700.0), (1500.0, 100.0)], 0)
    )
    cases.append(
        run("fallback_missing_api", None, [(1000.0, None), (3000.0, 100.0)], 0)
    )
    cases.append(
        run("fallback_missing_next_ts", None, [(1000.0, 200.0), (None, 100.0)], 0)
    )
    cases.append(
        run("fallback_missing_prev_ts", None, [(None, 200.0), (3000.0, 100.0)], 0)
    )
    cases.append(run("next_lookup_failed", None, HANDOFF_TURNS, 0, True))
    cases.append(run("past_final_turn", None, HANDOFF_TURNS, 1))
    return cases


# ---------------------------------------------------------------------------
# Continuation-on-return probe: what the strategy schedules when a credit
# returns, per terminal class (drives the REAL `handle_credit_return`)
# ---------------------------------------------------------------------------


def probe_continuation_on_return(strategy_cls):
    """Drive the pin's real `AgenticReplayStrategy.handle_credit_return` with
    stubbed credit issuer/scheduler and record the dispatch decision.

    Per case: `scheduled_s` — delays handed to `scheduler.schedule_later`;
    `issued` — `(conversation_id, turn_index)` passed to a blocking
    `issue_credit` (an immediate dispatch). Python AIPerf semantics under test
    (identical on both pins): a non-final return — success, generic error, or
    cancellation (the callback handler routes cancelled returns with
    `error=None`, `credit/callback_handler.py:542-556`) — continues the chain
    at the return plus the recorded `delay_ms`; a non-final context-overflow
    error or the final turn recycles the lane IMMEDIATELY (no delay).
    """
    import asyncio
    from collections import deque

    from aiperf.common.enums import (
        CacheBustTarget,
        ConversationBranchMode,
        CreditPhase,
    )
    from aiperf.common.mixins.aiperf_logger_mixin import AIPerfLoggerMixin

    class FakeCredit:
        """Duck-typed Credit for from_previous_credit/handle_credit_return."""

        def __init__(
            self, turn_index, num_turns, correlation_id="corr", conversation_id="trace"
        ):
            self.conversation_id = conversation_id
            self.x_correlation_id = correlation_id
            self.turn_index = turn_index
            self.num_turns = num_turns
            self.agent_depth = 0
            self.parent_correlation_id = None
            self.root_correlation_id = None
            self.counts_toward_phase_target = True
            self.branch_mode = ConversationBranchMode.FORK
            self.cache_bust_marker = None
            self.cache_bust_target = CacheBustTarget.NONE

        @property
        def is_final_turn(self):
            return self.turn_index == self.num_turns - 1

        @property
        def effective_root_correlation_id(self):
            return self.root_correlation_id or self.x_correlation_id

    class Recorders:
        def __init__(self):
            self.scheduled_s = []
            self.issued = []
            self._pending_coros = []

    def make_strategy(rec, next_delay_ms):
        strategy = object.__new__(strategy_cls)
        # The bare instance skips __init__; the logger mixin's attributes are
        # needed by the strategy's info/warning calls on the paths under test.
        AIPerfLoggerMixin.__init__(strategy)
        strategy.config = SimpleNamespace(phase=CreditPhase.PROFILING)
        strategy._session_tree_registry = None
        strategy._cache_warmup_duration = None
        strategy._accelerated_warmup_started = False
        strategy._in_flight_recycled = set()
        strategy._recycle_guard_order = deque()
        strategy._recycle_guard_max_window = 100
        strategy._session_marker = {}
        strategy._root_to_lane = {"corr": 0}
        strategy._correlation_to_lane = {"corr": 0}
        strategy._rootless_lane_outstanding = {}
        # e4bb additionally tracks per-root replay origins and clears them on
        # recycle; 625 has no such attribute.
        strategy._replay_origin_ms_by_root = {}
        strategy._cache_bust_ledger = SimpleNamespace(
            session_marker={}, recycle_pass={}
        )
        strategy._benchmark_id = "timing-probe"
        strategy._cache_bust_target = CacheBustTarget.NONE
        strategy.stop_checker = SimpleNamespace(can_start_new_session=lambda: True)

        async def issue_credit(turn):
            rec.issued.append((turn.conversation_id, turn.turn_index))

        def schedule_later(delay_s, coro, group_id=None):
            # e4bb additionally passes group_id; both pins schedule the
            # continuation at the same delay.
            rec.scheduled_s.append(delay_s)
            rec._pending_coros.append(coro)

        next_meta = SimpleNamespace(
            delay_ms=next_delay_ms, has_forks=False, no_request=False
        )
        meta = SimpleNamespace(
            turns=[SimpleNamespace(has_forks=False, no_request=False)],
            agent_depth=0,
        )
        strategy.conversation_source = SimpleNamespace(
            get_next_turn_metadata=lambda _credit: next_meta,
            next_recycle_conversation_id=lambda: "next-trace",
            _metadata_lookup={"next-trace": meta},
        )
        strategy.credit_issuer = SimpleNamespace(issue_credit=issue_credit)
        strategy.scheduler = SimpleNamespace(schedule_later=schedule_later)
        return strategy

    def run_case(name, turn_index, num_turns, error, next_delay_ms):
        rec = Recorders()
        strategy = make_strategy(rec, next_delay_ms)
        credit = FakeCredit(turn_index, num_turns)

        async def drive():
            await strategy.handle_credit_return(credit, error=error)
            for coro in rec._pending_coros:
                coro.close()

        asyncio.run(drive())
        return {
            "name": name,
            "turn_index": turn_index,
            "num_turns": num_turns,
            "error": error,
            "next_delay_ms": encode(next_delay_ms),
            "scheduled_s": rec.scheduled_s,
            "issued": [list(i) for i in rec.issued],
        }

    return [
        # Non-final success: continuation scheduled at return + delay.
        run_case("nonfinal_success", 0, 3, None, 250.0),
        # Non-final generic error: identical continuation (the error does not
        # alter the replay clock).
        run_case("nonfinal_generic_error", 0, 3, "upstream 500: boom", 250.0),
        # Non-final context-overflow error: terminal truncation — the lane
        # recycles IMMEDIATELY (fresh root turn 0, no delay).
        run_case(
            "nonfinal_overflow_error",
            0,
            3,
            "This model's maximum context length is exceeded",
            250.0,
        ),
        # Final turn: lane recycles immediately into the next root's turn 0.
        run_case("final_turn_recycles_immediately", 2, 3, None, None),
        # Zero recorded delay: continuation issued inline (no timer).
        run_case("nonfinal_zero_delay", 0, 3, None, 0.0),
    ]


# ---------------------------------------------------------------------------
# 62510dc2b main probe
# ---------------------------------------------------------------------------


def main_625(oracle: Path) -> dict:
    sys.path.insert(0, str(oracle / "src"))
    from aiperf.dataset.loader import _delay_cap as delay_cap625
    from aiperf.dataset.loader import weka_trace as weka625
    from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy

    out = probe_loader_functions(weka625, delay_cap625)

    # -- DelayCapTracker counter behavior (identical file in both pins) -----
    tracker = delay_cap625.DelayCapTracker(2.0)
    tracker_sequence = [None, math.nan, -5.0, 500.0, 5000.0, 1500.0, 9000.0]
    out["delay_cap_tracker_capped"] = {
        "cap_seconds": 2.0,
        "steps": [
            {"input_ms": encode(v), "output_ms": encode(tracker.clamp(v))}
            for v in tracker_sequence
        ],
        "capped_count": tracker.capped_count,
        "max_observed_ms": tracker.max_observed_ms,
        "non_finite_count": tracker.non_finite_count,
        "uncapped_huge_count": tracker.uncapped_huge_count,
    }
    tracker_uc = delay_cap625.DelayCapTracker(None)
    uc_sequence = [500.0, delay_cap625.UNCAPPED_DELAY_WARN_MS + 10_000.0, 30_000.0]
    out["delay_cap_tracker_uncapped"] = {
        "cap_seconds": None,
        "uncapped_delay_warn_ms": delay_cap625.UNCAPPED_DELAY_WARN_MS,
        "steps": [
            {"input_ms": encode(v), "output_ms": encode(tracker_uc.clamp(v))}
            for v in uc_sequence
        ],
        "capped_count": tracker_uc.capped_count,
        "max_observed_ms": tracker_uc.max_observed_ms,
        "non_finite_count": tracker_uc.non_finite_count,
        "uncapped_huge_count": tracker_uc.uncapped_huge_count,
    }

    # -- _IdleGapTimeWarp (62510dc2b ONLY; absent from the harness lineage) -
    warp = weka625._IdleGapTimeWarp([0.0, 20.0, 220.0, 300.0], 60.0)
    warp2 = weka625._IdleGapTimeWarp([0.0, 100.0, 400.0], 30.0)
    out["idle_gap_warp"] = {
        "disposition": "divergent: harness lineage removed the load-time warp for a "
        "runtime per-tree PROFILING idle watchdog; native follows the harness lineage",
        "present_625": True,
        "cases": [
            {
                "request_starts": [0.0, 20.0, 220.0, 300.0],
                "cap_seconds": 60.0,
                "map": [
                    [t, warp.map(t)]
                    for t in [
                        0.0,
                        10.0,
                        20.0,
                        50.0,
                        79.9,
                        80.0,
                        80.1,
                        150.0,
                        220.0,
                        300.0,
                    ]
                ],
            },
            {
                "request_starts": [0.0, 100.0, 400.0],
                "cap_seconds": 30.0,
                "map": [
                    [t, warp2.map(t)]
                    for t in [0.0, 100.0, 130.0, 131.0, 200.0, 400.0, 500.0]
                ],
            },
        ],
    }

    # -- _capped_warmup_lead_ms with the 625 cap source (trace idle cap) ----
    trace_cap_ms = 300_000.0

    def bare625(cap_ms):
        strategy = object.__new__(AgenticReplayStrategy)
        strategy._phase_offset_cap_ms = cap_ms
        strategy._handoff_returned_at_ns = {}
        return strategy

    out["capped_warmup_lead_ms"] = {
        "disposition": "function shape par (min with cap); CAP SOURCE divergent: 62510dc2b "
        "binds the trace idle cap (_phase_offset_cap_ms), harness lineage and native bind "
        "the system idle cap",
        "trace_cap_ms_625": trace_cap_ms,
        "cases": [
            {
                "lead_ms": lead,
                "expected_625": bare625(trace_cap_ms)._capped_warmup_lead_ms(lead),
            }
            for lead in WARMUP_LEAD_CASES
        ],
    }

    # -- _leading_idle_shift_ms (62510dc2b ONLY) -----------------------------
    shift_cases = [
        ([300.0, 800.0, 500.0], None),
        ([300.0, 800.0, 500.0], 100.0),
        ([50.0, 800.0], 100.0),
        ([100.0, 800.0], 100.0),
        ([None, 400.0, 900.0], 100.0),
        ([], 100.0),
    ]
    out["leading_idle_shift_ms"] = {
        "disposition": "divergent: 62510dc2b uniformly shifts every profiling offset by "
        "max(0, min - trace cap); harness lineage and native subtract the phase-wide "
        "minimum so the earliest stream fires at phase zero",
        "cases": [
            {
                "offsets_ms": offsets,
                "phase_offset_cap_ms": cap,
                "expected_625": bare625(cap)._leading_idle_shift_ms(iter(offsets)),
            }
            for offsets, cap in shift_cases
        ],
    }

    # -- Handoff base + residual (62510dc2b) ---------------------------------
    class StubSource625:
        def __init__(self, next_delay_ms, turns, raise_on_next=False):
            self._next_delay_ms = next_delay_ms
            self._turns = turns
            self._raise_on_next = raise_on_next

        def get_next_turn_metadata(self, _credit):
            if self._raise_on_next:
                raise KeyError("no next turn")
            return SimpleNamespace(delay_ms=self._next_delay_ms)

        def get_metadata(self, _conversation_id):
            return SimpleNamespace(
                turns=[
                    SimpleNamespace(timestamp_ms=ts, api_time_ms=api)
                    for ts, api in self._turns
                ]
            )

    out["handoff_base_delay_ms"] = {
        "disposition": "par: identical fallback chain on both pins and native "
        "handoff.rs base_delay_ms. 'next_lookup_failed' is not natively "
        "applicable: a stream with no next turn emits no handoff entry at all.",
        "cases": probe_handoff_base(AgenticReplayStrategy, StubSource625),
    }

    residual_cases = []
    for name, base_ms, elapsed_ms, cap_ms in [
        ("partial_drain", 500.0, 200.0, None),
        ("drain_exceeds_base", 500.0, 700.0, None),
        ("no_return_timestamp", 500.0, None, None),
        ("capped", 9000.0, 0.0, 1000.0),
        ("capped_after_elapsed", 9000.0, 8500.0, 1000.0),
    ]:
        strategy = bare625(cap_ms)
        strategy.conversation_source = StubSource625(base_ms, HANDOFF_TURNS)
        credit = SimpleNamespace(
            turn_index=0, conversation_id="conv", x_correlation_id="corr"
        )
        finalized_at_ns = 10_000_000_000
        if elapsed_ms is not None:
            strategy._handoff_returned_at_ns["corr"] = finalized_at_ns - int(
                elapsed_ms * 1_000_000
            )
        residual_cases.append(
            {
                "name": name,
                "base_delay_ms": base_ms,
                "elapsed_ms": elapsed_ms,
                "phase_offset_cap_ms": cap_ms,
                "expected_625_residual_ms": strategy._handoff_residual_delay_ms(
                    credit, finalized_at_ns=finalized_at_ns
                ),
            }
        )
    out["handoff_residual_delay_ms"] = {
        "disposition": "divergent: 62510dc2b subtracts warmup-drain wall time and clamps "
        "with the trace cap; harness lineage and native anchor on the tree replay origin "
        "max(0, next_ts - t*) with the identical end-to-start fallback",
        "cases": residual_cases,
    }

    out["continuation_on_return"] = {
        "disposition": "par: non-final returns (success, generic error, cancellation "
        "routed with error=None) schedule the continuation at the return plus the "
        "recorded delay_ms; non-final context overflow and final turns recycle the "
        "lane immediately. Native equivalent pinned under SimClock by "
        "agentic_replay/drive/continuation_timing_tests.rs",
        "cases": probe_continuation_on_return(AgenticReplayStrategy),
    }
    return out


# ---------------------------------------------------------------------------
# e4bb2f83 probe (runs in a subprocess with the e4bb checkout on sys.path)
# ---------------------------------------------------------------------------


def probe_e4bb(oracle: Path) -> dict:
    sys.path.insert(0, str(oracle / "src"))
    from aiperf.dataset.loader import _delay_cap as delay_cap_e4bb
    from aiperf.dataset.loader import weka_trace as weka_e4bb
    from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy

    out = probe_loader_functions(weka_e4bb, delay_cap_e4bb)
    out["idle_gap_warp_absent"] = not hasattr(weka_e4bb, "_IdleGapTimeWarp")

    # _capped_warmup_lead_ms with the e4bb cap source (system idle cap)
    system_cap_s = 10.0

    def bare_e4bb(system_cap_seconds):
        strategy = object.__new__(AgenticReplayStrategy)
        strategy._system_idle_gap_cap_seconds = system_cap_seconds
        return strategy

    out["capped_warmup_lead_ms"] = {
        "system_cap_seconds_e4bb": system_cap_s,
        "cases": [
            {
                "lead_ms": lead,
                "expected_e4bb": bare_e4bb(system_cap_s)._capped_warmup_lead_ms(lead),
            }
            for lead in WARMUP_LEAD_CASES
        ],
    }

    # _profiling_phase_t0_offset_ms: the harness-lineage spread anchor
    def t0_case(name, burst, trajectories):
        strategy = object.__new__(AgenticReplayStrategy)
        strategy._burst_phase_starts = burst
        strategy.conversation_source = SimpleNamespace(trajectories=trajectories)
        return {
            "name": name,
            "burst": burst,
            "expected_e4bb": strategy._profiling_phase_t0_offset_ms(),
        }

    def traj(offsets_waiting):
        states = tuple(
            SimpleNamespace(next_dispatch_offset_ms=o, waiting_on_children=w)
            for o, w in offsets_waiting
        )
        return SimpleNamespace(snapshot=SimpleNamespace(states=states))

    out["profiling_phase_t0_offset_ms"] = {
        "disposition": "harness-lineage spread anchor (native "
        "trajectory_source.rs profiling_phase_anchor_ms / "
        "profiling_dispatch_delays_ms port ed057829)",
        "cases": [
            t0_case(
                "spread_global_min",
                False,
                [traj([(300.0, False)]), traj([(800.0, False), (500.0, False)])],
            ),
            t0_case(
                "spread_skips_waiting", False, [traj([(50.0, True), (300.0, False)])]
            ),
            t0_case("burst_is_zero", True, [traj([(300.0, False)])]),
            t0_case(
                "missing_snapshot_is_zero", False, [SimpleNamespace(snapshot=None)]
            ),
            t0_case("empty_is_zero", False, []),
        ],
    }

    # _handoff_delay_ms / _handoff_replay_offset_ms (origin-anchored)
    class StubSourceE4BB:
        def __init__(self, turns):
            self._turns = turns

        def get_metadata(self, _conversation_id):
            if self._turns is None:
                raise KeyError("unknown conversation")
            return SimpleNamespace(turns=self._turns)

    def e4bb_turn(ts, api, delay):
        return SimpleNamespace(timestamp_ms=ts, api_time_ms=api, delay_ms=delay)

    def handoff_e4bb(name, origin_ms, turns, next_turn_index):
        strategy = object.__new__(AgenticReplayStrategy)
        strategy._replay_origin_ms_by_root = {}
        if origin_ms is not None:
            strategy._replay_origin_ms_by_root["root"] = origin_ms
        strategy.conversation_source = StubSourceE4BB(turns)
        return {
            "name": name,
            "origin_ms": origin_ms,
            "turns": [
                {
                    "timestamp_ms": encode(t.timestamp_ms),
                    "api_time_ms": encode(t.api_time_ms),
                    "delay_ms": encode(t.delay_ms),
                }
                for t in turns
            ],
            "next_turn_index": next_turn_index,
            "expected_e4bb_offset_ms": strategy._handoff_replay_offset_ms(
                "root", "conv", next_turn_index
            ),
            "expected_e4bb_base_delay_ms": strategy._handoff_delay_ms(
                "conv", next_turn_index
            ),
        }

    out["handoff_replay_offset_ms"] = {
        "disposition": "harness-lineage resume offset; native handoff.rs "
        "origin_anchored_offset_ms / base_delay_ms port this exactly",
        "cases": [
            # origin-anchored primary path
            handoff_e4bb(
                "origin_anchored",
                500.0,
                [e4bb_turn(1000.0, 200.0, None), e4bb_turn(3000.0, 100.0, 500.0)],
                1,
            ),
            # next turn before the origin floors at 0
            handoff_e4bb(
                "origin_ahead_floored",
                5000.0,
                [e4bb_turn(1000.0, 200.0, None), e4bb_turn(3000.0, 100.0, 500.0)],
                1,
            ),
            # timestamp-less next turn falls back to the recorded delay chain
            handoff_e4bb(
                "timestampless_next_falls_back_to_delay",
                500.0,
                [e4bb_turn(1000.0, 200.0, None), e4bb_turn(None, 100.0, 700.0)],
                1,
            ),
            # ... and to the timestamp chain when no delay is recorded
            handoff_e4bb(
                "timestampless_next_falls_back_to_chain",
                500.0,
                [e4bb_turn(1000.0, 200.0, None), e4bb_turn(None, 100.0, None)],
                1,
            ),
            # no origin at all -> the end-to-start chain (recorded delay wins)
            handoff_e4bb(
                "no_origin_uses_delay",
                None,
                [e4bb_turn(1000.0, 200.0, None), e4bb_turn(3000.0, 100.0, 500.0)],
                1,
            ),
            # no origin, no delay -> the timestamp chain
            handoff_e4bb(
                "no_origin_uses_chain",
                None,
                [e4bb_turn(1000.0, 200.0, None), e4bb_turn(3000.0, 100.0, None)],
                1,
            ),
        ],
    }

    out["continuation_on_return"] = {
        "disposition": "par: non-final returns (success, generic error, cancellation "
        "routed with error=None) schedule the continuation at the return plus the "
        "recorded delay_ms; non-final context overflow and final turns recycle the "
        "lane immediately. Native equivalent pinned under SimClock by "
        "agentic_replay/drive/continuation_timing_tests.rs",
        "cases": probe_continuation_on_return(AgenticReplayStrategy),
    }
    return out


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--e4bb-probe":
        oracle = Path(sys.argv[2]).resolve()
        verify_e4bb_content(oracle)
        if len(sys.argv) > 3:
            # Plugin-registry dist-info shim (see below).
            sys.path.insert(0, sys.argv[3])
        json.dump(probe_e4bb(oracle), sys.stdout, allow_nan=False)
        sys.stdout.write("\n")
        return

    oracle625 = Path(sys.argv[1]).resolve()
    pin625 = verify_checkout(oracle625, PIN_625)
    # The Python AIPerf plugin registry resolves through importlib entry points,
    # which a bare source checkout lacks; pass a minimal dist-info shim
    # directory (aiperf-0.0.0+oracle62510dc2b.dist-info with the
    # [aiperf.plugins] entry point) as the optional third argument.
    meta = sys.argv[3] if len(sys.argv) > 3 else None
    if meta:
        sys.path.insert(0, meta)
    result = {
        "meta": {
            "generator": "tests/fixtures/agentx/replay_timing_golden.py",
            "oracle_625": {"repo": "ai-dynamo/aiperf", "pin": pin625},
            "oracle_e4bb": {
                "repo": "SemiAnalysisAI/aiperf",
                "tag": "agentx-v1.0.12",
                "pin": PIN_E4BB,
            },
            "notes": [
                "Every expected value is the real output of the named pin's own function.",
                "divergent sections carry both pins' outputs; native follows the e4bb "
                "harness lineage.",
            ],
        },
        "pin_625": main_625(oracle625),
    }

    e4bb = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
    if e4bb is not None:
        verify_e4bb_content(e4bb)
        probe_cmd = [
            sys.executable,
            "-I",
            os.path.abspath(__file__),
            "--e4bb-probe",
            str(e4bb),
        ]
        if meta:
            probe_cmd.append(meta)
        probe = subprocess.run(
            probe_cmd,
            check=True,
            capture_output=True,
            text=True,
        )
        result["pin_e4bb"] = json.loads(probe.stdout)

    json.dump(result, sys.stdout, indent=1, allow_nan=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
