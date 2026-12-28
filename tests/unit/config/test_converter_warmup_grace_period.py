# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for warmup-grace-period gating in build_warmup.

Covers a former bug in ``aiperf.config.flags._converter_warmup``: setting
``--warmup-grace-period`` without ``--warmup-duration`` (e.g. with
``--warmup-request-count`` or ``--warmup-num-sessions``) silently emitted
``grace_period`` on a non-duration warmup phase, which v2 ``PhaseConfig``
then rejected with the cryptic
``Phase 'warmup': grace_period requires duration to be set``.

build_warmup now raises a clear, action-oriented error at convert-time so
the user sees which flag combination is incompatible.
"""

from __future__ import annotations

import pytest

from aiperf.config.flags._converter_profiling import build_profiling
from aiperf.config.flags._converter_warmup import build_warmup
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.config.flags.converter import convert_cli_to_aiperf
from aiperf.config.loader.errors import ConfigurationError


def _make_user(loadgen: CLIConfig) -> CLIConfig:
    endpoint = CLIConfig(url="http://localhost:8000/test", model_names=["test-model"])
    return CLIConfig(
        **endpoint.model_dump(exclude_unset=True),
        **loadgen.model_dump(exclude_unset=True),
    )


class TestWarmupGracePeriodRequiresDuration:
    """--warmup-grace-period without --warmup-duration must raise clearly."""

    def test_warmup_grace_period_with_request_count_raises(self):
        loadgen = CLIConfig(
            warmup_request_count=10,
            warmup_grace_period=5.0,
        )
        with pytest.raises(ValueError, match="--warmup-grace-period requires"):
            build_warmup(_make_user(loadgen))

    def test_warmup_grace_period_with_num_sessions_raises(self):
        loadgen = CLIConfig(
            warmup_num_sessions=5,
            warmup_grace_period=5.0,
        )
        with pytest.raises(ValueError, match="--warmup-duration"):
            build_warmup(_make_user(loadgen))

    def test_error_message_mentions_offending_flags(self):
        """Error guides the user toward both fixes (set duration / drop grace)."""
        loadgen = CLIConfig(
            warmup_request_count=10,
            warmup_grace_period=5.0,
        )
        with pytest.raises(ValueError) as exc:
            build_warmup(_make_user(loadgen))
        msg = str(exc.value)
        assert "--warmup-grace-period" in msg
        assert "--warmup-duration" in msg
        # Mentions the request-count / num-sessions alternative path.
        assert "warmup-request-count" in msg or "warmup-num-sessions" in msg


class TestWarmupGracePeriodSuccessPaths:
    """Valid combinations resolve cleanly to a duration-bounded warmup phase."""

    def test_warmup_duration_with_grace_period_resolves(self):
        loadgen = CLIConfig(
            warmup_duration=10.0,
            warmup_grace_period=5.0,
        )
        warmup = build_warmup(_make_user(loadgen))
        assert warmup is not None
        assert warmup["duration"] == 10.0
        assert warmup["grace_period"] == 5.0

    def test_warmup_duration_without_grace_period_resolves(self):
        loadgen = CLIConfig(warmup_duration=10.0)
        warmup = build_warmup(_make_user(loadgen))
        assert warmup is not None
        assert warmup["duration"] == 10.0
        assert "grace_period" not in warmup

    def test_warmup_request_count_without_grace_period_resolves(self):
        """--warmup-request-count alone is valid; only mixing it with
        --warmup-grace-period is the failure mode."""
        loadgen = CLIConfig(warmup_request_count=10)
        warmup = build_warmup(_make_user(loadgen))
        assert warmup is not None
        assert warmup["requests"] == 10
        assert "grace_period" not in warmup

    def test_no_warmup_trigger_returns_none(self):
        """With no warmup_* trigger field set, build_warmup returns None even
        if loadgen.warmup_grace_period happened to be defaulted (None)."""
        loadgen = CLIConfig(request_count=10)
        assert build_warmup(_make_user(loadgen)) is None

    def test_warmup_grace_period_alone_without_any_trigger_raises(self):
        """Ports v1 ``validate_warmup_grace_period``: passing only
        ``--warmup-grace-period`` (no count/sessions/duration trigger) used
        to be a silent no-op (build_warmup returned None and dropped the
        flag). Now it errors so the user discovers the missing trigger.
        """
        loadgen = CLIConfig(warmup_grace_period=5.0)
        with pytest.raises(ValueError, match="--warmup-grace-period.*without any"):
            build_warmup(_make_user(loadgen))


class TestWarmupMultiCapIndependence:
    """Every set warmup cap (--num-warmup-requests / --num-warmup-sessions /
    --warmup-duration) must be emitted INDEPENDENTLY so the warmup phase's
    AND-combined stop conditions end on whichever fires first -- mirroring v1's
    _build_warmup_config. A prior if/elif/elif dropped all but the highest cap.
    """

    def test_all_three_caps_survive(self):
        loadgen = CLIConfig(
            warmup_request_count=50,
            warmup_num_sessions=5,
            warmup_duration=30.0,
        )
        w = build_warmup(_make_user(loadgen))
        assert w["requests"] == 50
        assert w["sessions"] == 5
        assert w["duration"] == 30.0

    def test_requests_and_duration_both_survive(self):
        """The historical drop case: --num-warmup-requests once masked
        --warmup-duration (and grace_period then needs duration present)."""
        loadgen = CLIConfig(
            warmup_request_count=50,
            warmup_duration=30.0,
            warmup_grace_period=5.0,
        )
        w = build_warmup(_make_user(loadgen))
        assert w["requests"] == 50
        assert w["duration"] == 30.0
        assert w["grace_period"] == 5.0  # duration present -> grace_period allowed

    def test_single_cap_unaffected(self):
        w = build_warmup(_make_user(CLIConfig(warmup_request_count=10)))
        assert w["requests"] == 10
        assert "sessions" not in w
        assert "duration" not in w


class TestWarmupGracePeriodUnderScenario:
    """Under --scenario, --warmup-grace-period feeds the agentic warmup
    barrier (v1 parity) instead of requiring a warmup trigger/duration."""

    def test_warmup_grace_alone_with_scenario_returns_none(self):
        loadgen = CLIConfig(
            scenario="inferencex-agentx-mvp",
            warmup_grace_period=5.0,
        )
        assert build_warmup(_make_user(loadgen)) is None

    def test_warmup_grace_with_trigger_and_scenario_omits_phase_grace(self):
        """A non-duration warmup trigger + grace under a scenario must not
        raise; the declared warmup phase carries no grace_period (agentic
        replay ignores user-declared warmup phases; the barrier reads the
        grace off the profiling phase instead)."""
        loadgen = CLIConfig(
            scenario="inferencex-agentx-mvp",
            warmup_request_count=10,
            warmup_grace_period=5.0,
        )
        w = build_warmup(_make_user(loadgen))
        assert w is not None
        assert "grace_period" not in w

    def test_warmup_grace_routes_to_agentic_barrier_on_profiling_phase(self):
        loadgen = CLIConfig(
            scenario="inferencex-agentx-mvp",
            concurrency=8,
            warmup_grace_period=7.5,
        )
        prof = build_profiling(_make_user(loadgen))
        assert prof["agentic_warmup_grace_period"] == 7.5

    def test_explicit_agentic_warmup_grace_wins_over_warmup_grace(self):
        loadgen = CLIConfig(
            scenario="inferencex-agentx-mvp",
            concurrency=8,
            warmup_grace_period=7.5,
            agentic_warmup_grace_period=3.0,
        )
        prof = build_profiling(_make_user(loadgen))
        assert prof["agentic_warmup_grace_period"] == 3.0

    def test_no_scenario_keeps_strict_rejection(self):
        loadgen = CLIConfig(warmup_grace_period=5.0)
        with pytest.raises(ValueError, match="without any warmup trigger"):
            build_warmup(_make_user(loadgen))


class TestWarmupRequestConcurrencyUnderScenario:
    """Under --scenario, --warmup-request-concurrency routes onto the profiling
    phase so the auto-synthesized agentic warmup can throttle priming
    independently of profiling ``request_concurrency``."""

    def test_warmup_request_concurrency_routes_onto_profiling_phase(self):
        loadgen = CLIConfig(
            scenario="inferencex-agentx-mvp",
            concurrency=64,
            request_concurrency=32,
            warmup_request_concurrency=8,
        )
        prof = build_profiling(_make_user(loadgen))
        assert prof["agentic_warmup_request_concurrency"] == 8
        assert prof["request_concurrency"] == 32

    def test_warmup_request_concurrency_without_scenario_raises_naming_flag(self):
        loadgen = CLIConfig(
            concurrency=64,
            request_count=10,
            warmup_request_concurrency=8,
        )
        with pytest.raises(ConfigurationError, match="--warmup-request-concurrency"):
            convert_cli_to_aiperf(_make_user(loadgen))

    def test_warmup_request_concurrency_with_warmup_trigger_is_not_rejected(self):
        loadgen = CLIConfig(
            concurrency=64,
            request_count=10,
            warmup_request_count=5,
            warmup_request_concurrency=1,
        )
        cfg = convert_cli_to_aiperf(_make_user(loadgen))
        assert cfg is not None


class TestWarmupPrefillConcurrencyUnderScenario:
    """Under --scenario, --warmup-prefill-concurrency routes onto the profiling
    phase so the auto-synthesized agentic warmup can throttle prefill
    independently of profiling ``prefill_concurrency``."""

    def test_warmup_prefill_concurrency_alone_routes_onto_profiling_phase(self):
        loadgen = CLIConfig(
            scenario="inferencex-agentx-mvp",
            concurrency=64,
            warmup_prefill_concurrency=4,
        )
        prof = build_profiling(_make_user(loadgen))
        assert prof["agentic_warmup_prefill_concurrency"] == 4
        assert "prefill_concurrency" not in prof

    def test_warmup_prefill_concurrency_keeps_profiling_prefill_intact(self):
        loadgen = CLIConfig(
            scenario="inferencex-agentx-mvp",
            concurrency=64,
            prefill_concurrency=32,
            warmup_prefill_concurrency=8,
            warmup_request_concurrency=16,
        )
        prof = build_profiling(_make_user(loadgen))
        assert prof["agentic_warmup_prefill_concurrency"] == 8
        assert prof["agentic_warmup_request_concurrency"] == 16
        assert prof["prefill_concurrency"] == 32

    def test_warmup_prefill_above_warmup_request_cap_under_scenario_raises(self):
        import pydantic

        loadgen = CLIConfig(
            scenario="inferencex-agentx-mvp",
            concurrency=64,
            warmup_request_concurrency=8,
            warmup_prefill_concurrency=16,
        )
        with pytest.raises(
            pydantic.ValidationError, match="agentic_warmup_request_concurrency"
        ):
            convert_cli_to_aiperf(_make_user(loadgen))

    def test_warmup_prefill_concurrency_without_scenario_raises_naming_flag(self):
        loadgen = CLIConfig(
            concurrency=64,
            request_count=10,
            warmup_prefill_concurrency=4,
        )
        with pytest.raises(ConfigurationError, match="--warmup-prefill-concurrency"):
            convert_cli_to_aiperf(_make_user(loadgen))

    def test_both_warmup_caps_without_scenario_raise_naming_both_flags(self):
        loadgen = CLIConfig(
            concurrency=64,
            request_count=10,
            warmup_request_concurrency=8,
            warmup_prefill_concurrency=4,
        )
        with pytest.raises(ConfigurationError) as exc_info:
            convert_cli_to_aiperf(_make_user(loadgen))
        msg = str(exc_info.value)
        assert "--warmup-request-concurrency" in msg
        assert "--warmup-prefill-concurrency" in msg

    def test_warmup_prefill_concurrency_with_warmup_trigger_targets_warmup(self):
        loadgen = CLIConfig(
            concurrency=64,
            request_count=10,
            streaming=True,
            warmup_request_count=5,
            warmup_prefill_concurrency=2,
        )
        cfg = convert_cli_to_aiperf(_make_user(loadgen))
        phases = {phase.name: phase for phase in cfg.benchmark.phases}
        assert phases["warmup"].prefill_concurrency == 2
        assert phases["profiling"].prefill_concurrency is None

    def test_warmup_prefill_above_ignored_warmup_concurrency_is_accepted(self):
        loadgen = CLIConfig(
            scenario="inferencex-agentx-mvp",
            concurrency=64,
            prefill_concurrency=32,
            warmup_request_count=50,
            warmup_concurrency=2,
            warmup_prefill_concurrency=4,
        )
        cfg = convert_cli_to_aiperf(_make_user(loadgen))
        phases = {phase.name: phase for phase in cfg.benchmark.phases}
        assert phases["profiling"].agentic_warmup_prefill_concurrency == 4
        assert phases["profiling"].prefill_concurrency == 32
        assert phases["warmup"].concurrency == 2
        assert phases["warmup"].prefill_concurrency is None

    def test_warmup_caps_kept_when_rate_phase_opts_out_of_agentic_replay(self):
        loadgen = CLIConfig(
            scenario="inferencex-agentx-mvp",
            unsafe_override=True,
            request_rate=5.0,
            concurrency=64,
            warmup_request_count=50,
            warmup_request_concurrency=8,
            warmup_prefill_concurrency=4,
        )
        cfg = convert_cli_to_aiperf(_make_user(loadgen))
        warmup = next(p for p in cfg.benchmark.phases if p.name == "warmup")
        assert warmup.prefill_concurrency == 4
        assert warmup.request_concurrency == 8
        profiling = next(p for p in cfg.benchmark.phases if p.name == "profiling")
        assert profiling.agentic_warmup_prefill_concurrency is None
        assert profiling.agentic_warmup_request_concurrency is None

    def test_warmup_prefill_without_trigger_raises_when_rate_phase_opts_out(self):
        loadgen = CLIConfig(
            scenario="inferencex-agentx-mvp",
            unsafe_override=True,
            request_rate=5.0,
            concurrency=64,
            warmup_prefill_concurrency=4,
        )
        with pytest.raises(ConfigurationError, match="--warmup-prefill-concurrency"):
            convert_cli_to_aiperf(_make_user(loadgen))

    def test_scenario_streaming_applies_before_speculative_recipe_validation(self):
        cli = CLIConfig(
            model_names=["test-model"],
            url="http://localhost:8000",
            scenario="inferencex-agentx-mvp",
            search_recipe="concurrency-ramp",
            unsafe_override=True,
            warmup_prefill_concurrency=1,
        )
        cfg = convert_cli_to_aiperf(cli)
        profiling = next(p for p in cfg.benchmark.phases if p.name == "profiling")
        assert profiling.agentic_warmup_prefill_concurrency == 1


class TestWarmupPrefillMirrorClampsToWarmupRequestCap:
    """The profiling prefill cap is mirrored onto the synthesized warmup; it must
    not exceed the warmup's own request cap."""

    def test_mirrored_prefill_clamped_to_warmup_request_cap(self):
        loadgen = CLIConfig(
            warmup_request_count=10,
            prefill_concurrency=32,
            warmup_request_concurrency=8,
        )
        warmup = build_warmup(_make_user(loadgen))
        assert warmup["prefill_concurrency"] == 8
        assert warmup["request_concurrency"] == 8

    def test_mirrored_prefill_without_warmup_request_cap_is_kept(self):
        loadgen = CLIConfig(warmup_request_count=10, prefill_concurrency=32)
        warmup = build_warmup(_make_user(loadgen))
        assert warmup["prefill_concurrency"] == 32
        assert "request_concurrency" not in warmup

    def test_prefill_above_warmup_request_cap_converts_without_error(self):
        loadgen = CLIConfig(
            streaming=True,
            concurrency=64,
            request_count=100,
            prefill_concurrency=32,
            warmup_request_count=10,
            warmup_request_concurrency=8,
        )
        cfg = convert_cli_to_aiperf(_make_user(loadgen))
        assert cfg is not None


def _warmup_profiling_prefill_pairs(cfg) -> list[tuple[int, int]]:
    from aiperf.config.loader.plan import build_benchmark_plan

    plan = build_benchmark_plan(cfg)
    pairs = []
    for config in plan.configs:
        prefill = {p.name: p.prefill_concurrency for p in config.phases}
        pairs.append((prefill["warmup"], prefill["profiling"]))
    return sorted(pairs)


class TestSweptPrefillClampsToWarmupRequestCap:
    """A swept --prefill-concurrency list is clamped per value, keeping it a sweep."""

    def test_list_prefill_with_request_concurrency_cap_converts_without_error(self):
        loadgen = CLIConfig(
            streaming=True,
            concurrency=16,
            request_concurrency=4,
            prefill_concurrency="2,4",
            warmup_request_count=10,
        )
        cfg = convert_cli_to_aiperf(_make_user(loadgen))
        assert cfg.sweep.parameters["phases.warmup.prefill_concurrency"] == [2, 4]
        assert _warmup_profiling_prefill_pairs(cfg) == [
            (2, 2),
            (2, 4),
            (4, 2),
            (4, 4),
        ]

    def test_list_prefill_with_warmup_request_concurrency_clamps_each_value(self):
        loadgen = CLIConfig(
            streaming=True,
            concurrency=16,
            prefill_concurrency="2,4",
            warmup_request_count=10,
            warmup_request_concurrency=3,
        )
        cfg = convert_cli_to_aiperf(_make_user(loadgen))
        assert cfg.sweep.parameters["phases.warmup.prefill_concurrency"] == [2, 3]
        assert _warmup_profiling_prefill_pairs(cfg) == [
            (2, 2),
            (2, 4),
            (3, 2),
            (3, 4),
        ]

    def test_grid_duplicates_after_clamp_collapse_to_scalar_warmup_prefill(self):
        loadgen = CLIConfig(
            streaming=True,
            concurrency=16,
            prefill_concurrency="2,4",
            warmup_request_count=10,
            warmup_request_concurrency=1,
        )
        cfg = convert_cli_to_aiperf(_make_user(loadgen))
        assert "phases.warmup.prefill_concurrency" not in cfg.sweep.parameters
        assert _warmup_profiling_prefill_pairs(cfg) == [(1, 2), (1, 4)]

    def test_zip_sweep_keeps_clamped_list_length_and_pairs_by_position(self):
        loadgen = CLIConfig(
            streaming=True,
            concurrency=16,
            prefill_concurrency="2,4",
            warmup_request_count=10,
            warmup_request_concurrency=3,
            sweep_type="zip",
        )
        cfg = convert_cli_to_aiperf(_make_user(loadgen))
        assert cfg.sweep.type == "zip"
        assert cfg.sweep.parameters["phases.warmup.prefill_concurrency"] == [2, 3]
        assert _warmup_profiling_prefill_pairs(cfg) == [(2, 2), (3, 4)]

    def test_zip_sweep_does_not_collapse_duplicate_clamped_values(self):
        loadgen = CLIConfig(
            streaming=True,
            concurrency=16,
            prefill_concurrency="2,4",
            warmup_request_count=10,
            warmup_request_concurrency=1,
            sweep_type="zip",
        )
        cfg = convert_cli_to_aiperf(_make_user(loadgen))
        assert cfg.sweep.parameters["phases.warmup.prefill_concurrency"] == [1, 1]
        assert _warmup_profiling_prefill_pairs(cfg) == [(1, 2), (1, 4)]
