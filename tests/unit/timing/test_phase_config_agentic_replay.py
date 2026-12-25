# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AGENTIC_REPLAY warmup/profiling CreditPhaseConfig construction."""

import pydantic
import pytest
from pytest import param

from aiperf.common.enums import CreditPhase
from aiperf.config.phases import BasePhaseConfig, PhaseConfig
from aiperf.plugin.enums import TimingMode
from aiperf.timing.config import (
    AGENTIC_WARMUP_PHASE_NAME,
    _build_agentic_warmup_config,
    _build_profiling_config,
)
from aiperf.timing.request_cancellation import RequestCancellationConfig

_PHASE_ADAPTER = pydantic.TypeAdapter(PhaseConfig)


def _ar_profiling_phase(concurrency: int = 10, duration: float = 900) -> PhaseConfig:
    """Build the AGENTIC_REPLAY profiling phase (with timing_mode stamped) that the auto-warmup is sized from, routing through the agentic path."""
    return _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": concurrency,
            "duration": duration,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
        }
    )


def test_warmup_config_uses_agentic_replay_when_top_level_is_agentic_replay() -> None:
    phase = _ar_profiling_phase()
    warmup = _build_agentic_warmup_config(phase)
    assert warmup is not None
    assert warmup.timing_mode == TimingMode.AGENTIC_REPLAY
    assert warmup.phase == CreditPhase.WARMUP


def test_profiling_config_propagates_cap() -> None:
    phase = _ar_profiling_phase()
    profiling = _build_profiling_config(
        phase,
        default_cancellation=RequestCancellationConfig(),
        phase_index=0,
        profiling_index=0,
    )
    assert profiling.timing_mode == TimingMode.AGENTIC_REPLAY
    assert profiling.phase == CreditPhase.PROFILING


def test_warmup_request_concurrency_falls_back_to_profiling() -> None:
    """Without a warmup-specific value, the warmup inherits the profiling request cap."""
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 64,
            "request_concurrency": 32,
            "duration": 900,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
        }
    )
    warmup = _build_agentic_warmup_config(phase)
    assert warmup is not None
    assert warmup.request_concurrency == 32


def test_warmup_request_concurrency_overrides_profiling() -> None:
    """A warmup-specific cap throttles priming without shrinking the burst size."""
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 64,
            "request_concurrency": 32,
            "agentic_warmup_request_concurrency": 8,
            "duration": 900,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
        }
    )
    warmup = _build_agentic_warmup_config(phase)
    assert warmup is not None
    assert warmup.request_concurrency == 8
    # Every profiling lane is still primed, so the burst tracks profiling concurrency.
    assert warmup.total_expected_requests == 64


@pytest.mark.parametrize(
    "prefill,expected_prefill",
    [param(32, 8, id="clamped-to-warmup-request-cap"), param(4, 4, id="under-cap-kept")],
)  # fmt: skip
def test_warmup_prefill_concurrency_clamped_to_warmup_request_concurrency(
    prefill: int, expected_prefill: int
) -> None:
    """The copied profiling prefill cap must fit under the warmup's tighter request cap."""
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 64,
            "prefill_concurrency": prefill,
            "request_concurrency": 32,
            "agentic_warmup_request_concurrency": 8,
            "duration": 900,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
        }
    )
    warmup = _build_agentic_warmup_config(phase)
    assert warmup is not None
    assert warmup.prefill_concurrency == expected_prefill
    assert warmup.request_concurrency == 8


def test_agentic_warmup_prefill_concurrency_alone_leaves_profiling_unbounded() -> None:
    """Explicit warmup prefill caps warmup without throttling profiling prefill."""
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 64,
            "duration": 900,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
            "agentic_warmup_prefill_concurrency": 4,
        }
    )
    warmup = _build_agentic_warmup_config(phase)
    profiling = _build_profiling_config(
        phase,
        default_cancellation=RequestCancellationConfig(),
        phase_index=0,
        profiling_index=0,
    )
    assert warmup is not None
    assert warmup.prefill_concurrency == 4
    assert profiling.prefill_concurrency is None


@pytest.mark.parametrize(
    "profiling_prefill,warmup_prefill",
    [
        param(32, 4, id="lower-than-profiling"),
        param(4, 16, id="higher-than-profiling"),
    ],
)  # fmt: skip
def test_agentic_warmup_prefill_concurrency_overrides_profiling(
    profiling_prefill: int, warmup_prefill: int
) -> None:
    """Explicit warmup prefill replaces profiling prefill on the synthesized warmup."""
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 64,
            "prefill_concurrency": profiling_prefill,
            "duration": 900,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
            "agentic_warmup_prefill_concurrency": warmup_prefill,
        }
    )
    warmup = _build_agentic_warmup_config(phase)
    profiling = _build_profiling_config(
        phase,
        default_cancellation=RequestCancellationConfig(),
        phase_index=0,
        profiling_index=0,
    )
    assert warmup is not None
    assert warmup.prefill_concurrency == warmup_prefill
    assert profiling.prefill_concurrency == profiling_prefill


@pytest.mark.parametrize(
    "extra_fields,match",
    [
        param(
            {"concurrency": 8, "agentic_warmup_prefill_concurrency": 16},
            "must be <= concurrency",
            id="exceeds-concurrency",
        ),
        param(
            {
                "concurrency": 64,
                "agentic_warmup_request_concurrency": 8,
                "agentic_warmup_prefill_concurrency": 16,
            },
            "must be <= agentic_warmup_request_concurrency",
            id="exceeds-warmup-request-concurrency",
        ),
        param(
            {
                "concurrency": 64,
                "request_concurrency": 8,
                "agentic_warmup_prefill_concurrency": 16,
            },
            "must be <= request_concurrency",
            id="exceeds-profiling-request-concurrency-fallback",
        ),
    ],
)  # fmt: skip
def test_agentic_warmup_prefill_concurrency_invalid_caps_raise(
    extra_fields: dict[str, int], match: str
) -> None:
    with pytest.raises(pydantic.ValidationError, match=match):
        _PHASE_ADAPTER.validate_python(
            {
                "name": "profiling",
                "type": "concurrency",
                "duration": 900,
                "timing_mode": TimingMode.AGENTIC_REPLAY,
                **extra_fields,
            }
        )


def test_agentic_warmup_prefill_concurrency_uses_effective_warmup_request_cap() -> None:
    """Warmup prefill validates against agentic_warmup_request_concurrency, not a tighter profiling request_concurrency."""
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 64,
            "request_concurrency": 8,
            "agentic_warmup_request_concurrency": 16,
            "agentic_warmup_prefill_concurrency": 12,
            "duration": 900,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
        }
    )
    warmup = _build_agentic_warmup_config(phase)
    assert warmup is not None
    assert warmup.request_concurrency == 16
    assert warmup.prefill_concurrency == 12


def test_warmup_config_total_expected_requests_set() -> None:
    """Warmup config has a non-None ``total_expected_requests`` so the sending-complete stop condition can fire."""
    phase = _ar_profiling_phase(concurrency=10)
    warmup = _build_agentic_warmup_config(phase)
    assert warmup is not None
    assert warmup.total_expected_requests is not None
    assert warmup.total_expected_requests == 10


def test_warmup_config_total_expected_requests_tracks_concurrency() -> None:
    """The count target matches ``concurrency`` (the burst size in the common case)."""
    for concurrency in (1, 7, 64):
        phase = _ar_profiling_phase(concurrency=concurrency)
        warmup = _build_agentic_warmup_config(phase)
        assert warmup is not None
        assert warmup.total_expected_requests == concurrency


def test_warmup_grace_defaults_to_infinity() -> None:
    """With no ``agentic_warmup_grace_period`` set, the warmup barrier waits indefinitely (inf) until every primed trajectory returns."""
    phase = _ar_profiling_phase()
    warmup = _build_agentic_warmup_config(phase)
    assert warmup is not None
    assert warmup.grace_period_sec == float("inf")


def test_warmup_grace_uses_agentic_warmup_grace_period() -> None:
    """The agentic warmup barrier grace comes from ``agentic_warmup_grace_period``, not from the profiling phase's own ``grace_period``."""
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 10,
            "duration": 900,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
            "agentic_warmup_grace_period": 30.0,
        }
    )
    warmup = _build_agentic_warmup_config(phase)
    assert warmup is not None
    assert warmup.grace_period_sec == 30.0


def test_warmup_grace_ignores_profiling_grace_period() -> None:
    """The profiling phase's own ``grace_period`` must not leak into the agentic warmup barrier, which stays infinite absent ``agentic_warmup_grace_period``."""
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 10,
            "duration": 900,
            "grace_period": 45.0,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
        }
    )
    warmup = _build_agentic_warmup_config(phase)
    assert warmup is not None
    assert warmup.grace_period_sec == float("inf")


def test_warmup_grace_zero_is_honored() -> None:
    """A zero grace is a real value (drain immediately), distinct from unset (wait forever)."""
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 10,
            "duration": 900,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
            "agentic_warmup_grace_period": 0.0,
        }
    )
    warmup = _build_agentic_warmup_config(phase)
    assert warmup is not None
    assert warmup.grace_period_sec == 0.0


def test_cache_warmup_uses_strategy_controlled_stop() -> None:
    """With --agentic-cache-warmup-duration set, the warmup phase is strategy-terminated: the request cap is dropped, the duration is threaded onto the config, and the drain is bounded by max(benchmark grace, min(cache_warmup_duration, 300s))."""
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 10,
            "duration": 900,
            "grace_period": 30.0,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
            "agentic_cache_warmup_duration": 600.0,
        }
    )

    warmup = _build_agentic_warmup_config(phase)

    assert warmup is not None
    assert warmup.total_expected_requests is None
    assert warmup.agentic_cache_warmup_duration_sec == 600.0
    assert warmup.grace_period_sec == 300.0


def test_cache_warmup_request_budget_scales_with_concurrency() -> None:
    """The deterministic budget becomes an exact global backstop while the strategy enforces the same quota independently on each lane."""
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 16,
            "duration": 900,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
            "warmup_requests_per_lane": 10,
        }
    )

    warmup = _build_agentic_warmup_config(phase)

    assert warmup is not None
    assert warmup.total_expected_requests == 160
    assert warmup.agentic_cache_warmup_duration_sec is None
    assert warmup.warmup_requests_per_lane == 10
    assert warmup.grace_period_sec == float("inf")


def test_cache_warmup_grace_uses_short_duration_without_benchmark_grace() -> None:
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 10,
            "duration": 900,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
            "agentic_cache_warmup_duration": 2.0,
        }
    )

    warmup = _build_agentic_warmup_config(phase)

    assert warmup is not None
    assert warmup.grace_period_sec == 2.0


def test_cache_warmup_grace_keeps_larger_benchmark_grace() -> None:
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 10,
            "duration": 900,
            "grace_period": 30.0,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
            "agentic_cache_warmup_duration": 2.0,
        }
    )

    warmup = _build_agentic_warmup_config(phase)

    assert warmup is not None
    assert warmup.grace_period_sec == 30.0


def test_cache_warmup_explicit_warmup_grace_overrides_benchmark_grace() -> None:
    phase = _PHASE_ADAPTER.validate_python(
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 10,
            "duration": 900,
            "grace_period": 30.0,
            "timing_mode": TimingMode.AGENTIC_REPLAY,
            "agentic_cache_warmup_duration": 600.0,
            "agentic_warmup_grace_period": 7.0,
        }
    )

    warmup = _build_agentic_warmup_config(phase)

    assert warmup is not None
    assert warmup.grace_period_sec == 7.0


def test_build_agentic_warmup_config_synthesized_phase_stamps_reserved_identity() -> (
    None
):
    """The synthesized warmup carries an explicit name and kind, not None."""
    warmup = _build_agentic_warmup_config(_ar_profiling_phase())

    assert warmup is not None
    assert warmup.phase_name == AGENTIC_WARMUP_PHASE_NAME
    assert warmup.phase_kind == "warmup"
    # ``phase_index`` addresses cfg.phases; the synthesized warmup is not in
    # that list, so it stays unindexed (and stays out of per-phase artifacts).
    assert warmup.phase_index is None
    assert warmup.profiling_index is None


def test_agentic_warmup_phase_name_rejected_as_user_phase_name_raises_error() -> None:
    """No user-declared phase can collide: the name pattern admits no '.'."""
    with pytest.raises(pydantic.ValidationError):
        _PHASE_ADAPTER.validate_python(
            {
                "name": AGENTIC_WARMUP_PHASE_NAME,
                "kind": "warmup",
                "type": "concurrency",
                "concurrency": 1,
                "duration": 1,
            }
        )


def test_agentic_warmup_phase_name_is_a_safe_path_segment() -> None:
    """The reserved name is used in logs and status; keep it path-safe."""
    assert "/" not in AGENTIC_WARMUP_PHASE_NAME
    assert not AGENTIC_WARMUP_PHASE_NAME.startswith(".")
    assert not AGENTIC_WARMUP_PHASE_NAME.endswith(".")
    assert (
        AGENTIC_WARMUP_PHASE_NAME.split(".", 1)[0].upper()
        not in BasePhaseConfig._windows_reserved_phase_names
    )
