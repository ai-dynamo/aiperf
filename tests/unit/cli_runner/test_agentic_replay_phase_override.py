# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression: AGENTIC_REPLAY phase flags override YAML-supplied phases."""

from __future__ import annotations

import pathlib

import pydantic
import pytest

from aiperf.common.enums import TrajectoryStartWeighting
from aiperf.config.flags import CLIConfig
from aiperf.config.flags.resolver import resolve_config
from aiperf.config.loader.errors import ConfigurationError
from aiperf.config.loader.plan import build_benchmark_plan

TEMPLATES_DIR = (
    pathlib.Path(__file__).resolve().parents[3]
    / "src"
    / "aiperf"
    / "config"
    / "templates"
)


def _profiling_phase(cfg):  # noqa: ANN001
    for phase in cfg.benchmark.phases:
        if phase.name == "profiling":
            return phase
    return None


def _cli(**kwargs) -> CLIConfig:
    """Build a CLIConfig with only the given fields marked explicitly set."""
    return CLIConfig(**CLIConfig(**kwargs).model_dump(exclude_unset=True))


_AGENTIC_PROFILING_YAML = """\
schemaVersion: "2.0"
benchmark:
  model: meta-llama/Llama-3.1-8B-Instruct
  endpoint:
    url: http://localhost:8000
    type: chat
  dataset:
    type: synthetic
    entries: 100
    prompts:
      isl: 512
      osl: 128
  phases:
    type: concurrency
    concurrency: 8
    requests: 100
    timingMode: agentic_replay
"""


def _agentic_yaml(
    tmp_path: pathlib.Path, warmup_requests_per_lane: int | None = None
) -> pathlib.Path:
    """A YAML whose profiling phase resolves to AGENTIC_REPLAY, needed because ``validate_agentic_cache_warmup`` rejects ``--agentic-cache-warmup-duration`` on a non-agentic run."""
    path = tmp_path / "agentic_profiling.yaml"
    yaml = _AGENTIC_PROFILING_YAML
    if warmup_requests_per_lane is not None:
        yaml = yaml.replace(
            "    timingMode: agentic_replay\n",
            "    timingMode: agentic_replay\n"
            f"    warmupRequestsPerLane: {warmup_requests_per_lane}\n",
        )
    path.write_text(yaml)
    return path


def test_agentic_cache_warmup_duration_overrides_yaml_profiling_phase(
    tmp_path: pathlib.Path,
) -> None:
    """``--agentic-cache-warmup-duration`` overlays the YAML profiling phase despite not being in ``LOADGEN_FIELDS``."""
    cfg = resolve_config(
        _cli(agentic_cache_warmup_duration=30.0), _agentic_yaml(tmp_path)
    )
    assert _profiling_phase(cfg).agentic_cache_warmup_duration == 30.0


def test_agentic_cache_warmup_request_budget_overrides_yaml_profiling_phase(
    tmp_path: pathlib.Path,
) -> None:
    cfg = resolve_config(
        _cli(warmup_requests_per_lane=10),
        _agentic_yaml(tmp_path, warmup_requests_per_lane=3),
    )
    phase = _profiling_phase(cfg)
    assert phase.agentic_cache_warmup_duration is None
    assert phase.warmup_requests_per_lane == 10


def test_agentic_replay_sibling_flags_override_yaml_profiling_phase() -> None:
    """The four sibling agentic-replay phase flags overlay the profiling phase."""
    cfg = resolve_config(
        _cli(
            burst_phase_starts=True,
            failed_request_threshold=0.5,
            trajectory_start_min_ratio=0.1,
            trajectory_start_max_ratio=0.9,
            trajectory_start_weighting=TrajectoryStartWeighting.OUTPUT_TOKENS,
        ),
        TEMPLATES_DIR / "minimal.yaml",
    )
    phase = _profiling_phase(cfg)
    assert phase.burst_phase_starts is True
    assert phase.failed_request_threshold == 0.5
    assert phase.trajectory_start_min_ratio == 0.1
    assert phase.trajectory_start_max_ratio == 0.9
    assert phase.trajectory_start_weighting == TrajectoryStartWeighting.OUTPUT_TOKENS


def test_no_agentic_flags_leaves_phase_defaults_intact() -> None:
    """Without the flags, the profiling phase keeps its defaults."""
    cfg = resolve_config(CLIConfig(), TEMPLATES_DIR / "minimal.yaml")
    phase = _profiling_phase(cfg)
    assert phase.agentic_cache_warmup_duration is None
    assert phase.burst_phase_starts is False
    assert phase.trajectory_start_weighting == TrajectoryStartWeighting.NONE


_AGENTIC_WARMUP_PROFILING_YAML = """\
schemaVersion: "2.0"
benchmark:
  model: meta-llama/Llama-3.1-8B-Instruct
  endpoint:
    url: http://localhost:8000/v1/chat/completions
    type: chat
  dataset:
    type: synthetic
    entries: 100
    prompts:
      isl: 512
      osl: 128
  warmup:
    type: concurrency
    requests: 100
    concurrency: 8
  profiling:
    type: concurrency
    requests: 100
    concurrency: 64
    timingMode: agentic_replay
"""


def test_agentic_warmup_does_not_clobber_warmup_phase(
    tmp_path: pathlib.Path,
) -> None:
    """The overlay targets the profiling phase only; warmup is preserved."""
    path = tmp_path / "agentic_warmup_profiling.yaml"
    path.write_text(_AGENTIC_WARMUP_PROFILING_YAML)
    cfg = resolve_config(_cli(agentic_cache_warmup_duration=30.0), path)
    assert _profiling_phase(cfg).agentic_cache_warmup_duration == 30.0
    for phase in cfg.benchmark.phases:
        if phase.name == "warmup":
            assert getattr(phase, "agentic_cache_warmup_duration", None) is None


def _scenario_yaml(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "scenario_profiling.yaml"
    path.write_text(
        _AGENTIC_PROFILING_YAML.replace(
            "benchmark:\n", "benchmark:\n  scenario: inferencex-agentx-mvp\n", 1
        )
    )
    return path


def test_warmup_request_concurrency_routes_to_agentic_warmup_for_yaml_scenario(
    tmp_path: pathlib.Path,
) -> None:
    """A scenario named in the config file routes --warmup-request-concurrency onto the synthesized agentic warmup rather than demanding a warmup phase."""
    cfg = resolve_config(_cli(warmup_request_concurrency=8), _scenario_yaml(tmp_path))
    assert _profiling_phase(cfg).agentic_warmup_request_concurrency == 8


def _templated_scenario_yaml(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "templated_scenario_profiling.yaml"
    path.write_text(
        "variables:\n  scenario_name: inferencex-agentx-mvp\n"
        + _AGENTIC_PROFILING_YAML.replace(
            "benchmark:\n", 'benchmark:\n  scenario: "{{ scenario_name }}"\n', 1
        )
    )
    return path


def test_warmup_request_concurrency_resolves_templated_yaml_scenario(
    tmp_path: pathlib.Path,
) -> None:
    """A Jinja-templated scenario must resolve on the pre-Jinja pass too, not reach get_scenario as raw template text."""
    cfg = resolve_config(
        _cli(warmup_request_concurrency=8), _templated_scenario_yaml(tmp_path)
    )
    assert _profiling_phase(cfg).agentic_warmup_request_concurrency == 8


def _streaming_agentic_yaml(
    tmp_path: pathlib.Path,
    *,
    extra_phase_yaml: str = "",
    streaming: bool = True,
    timing_mode: str = "agentic_replay",
    variables_yaml: str = "",
) -> pathlib.Path:
    path = tmp_path / "streaming_agentic.yaml"
    yaml = variables_yaml + _AGENTIC_PROFILING_YAML.replace(
        "    type: chat\n",
        f"    type: chat\n    streaming: {'true' if streaming else 'false'}\n",
    ).replace(
        "    timingMode: agentic_replay\n",
        f"    timingMode: {timing_mode}\n{extra_phase_yaml}",
    )
    path.write_text(yaml)
    return path


def test_warmup_prefill_concurrency_routes_for_yaml_timing_mode_agentic_replay(
    tmp_path: pathlib.Path,
) -> None:
    """--warmup-prefill-concurrency routes onto the profiling phase when YAML sets timingMode: agentic_replay without a scenario."""
    cfg = resolve_config(
        _cli(warmup_prefill_concurrency=4),
        _streaming_agentic_yaml(
            tmp_path, extra_phase_yaml="    prefillConcurrency: 8\n"
        ),
    )
    phase = _profiling_phase(cfg)
    assert phase.agentic_warmup_prefill_concurrency == 4
    assert phase.prefill_concurrency == 8


def test_warmup_request_concurrency_routes_for_yaml_timing_mode_agentic_replay(
    tmp_path: pathlib.Path,
) -> None:
    """--warmup-request-concurrency also routes cleanly under YAML timingMode: agentic_replay without a scenario."""
    cfg = resolve_config(
        _cli(warmup_request_concurrency=4),
        _streaming_agentic_yaml(tmp_path),
    )
    assert _profiling_phase(cfg).agentic_warmup_request_concurrency == 4


def test_warmup_prefill_concurrency_overrides_yaml_camel_case_field(
    tmp_path: pathlib.Path,
) -> None:
    """CLI --warmup-prefill-concurrency wins over YAML agenticWarmupPrefillConcurrency."""
    cfg = resolve_config(
        _cli(warmup_prefill_concurrency=2),
        _streaming_agentic_yaml(
            tmp_path, extra_phase_yaml="    agenticWarmupPrefillConcurrency: 6\n"
        ),
    )
    assert _profiling_phase(cfg).agentic_warmup_prefill_concurrency == 2


def test_warmup_prefill_concurrency_resolves_templated_yaml_timing_mode(
    tmp_path: pathlib.Path,
) -> None:
    """A Jinja-templated timingMode resolves on the rendered pass and replays cleanly onto the pre-Jinja pass."""
    cfg = resolve_config(
        _cli(warmup_prefill_concurrency=4),
        _streaming_agentic_yaml(
            tmp_path,
            timing_mode='"{{ mode }}"',
            variables_yaml="variables:\n  mode: agentic_replay\n",
        ),
    )
    assert _profiling_phase(cfg).agentic_warmup_prefill_concurrency == 4


def test_warmup_prefill_concurrency_allowed_for_yaml_scenario_without_streaming_flag(
    tmp_path: pathlib.Path,
) -> None:
    """A scenario with require_streaming=True auto-enables streaming post-construction, so omitted streaming must not fail validation."""
    cfg = resolve_config(
        _cli(warmup_prefill_concurrency=4),
        _scenario_yaml(tmp_path),
    )
    assert _profiling_phase(cfg).agentic_warmup_prefill_concurrency == 4


def test_warmup_prefill_concurrency_rejects_explicit_streaming_false_under_scenario(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "scenario_no_streaming.yaml"
    path.write_text(
        _AGENTIC_PROFILING_YAML.replace(
            "benchmark:\n", "benchmark:\n  scenario: inferencex-agentx-mvp\n", 1
        ).replace("    type: chat\n", "    type: chat\n    streaming: false\n")
    )
    with pytest.raises(pydantic.ValidationError, match="streaming"):
        resolve_config(_cli(warmup_prefill_concurrency=4), path)


def test_warmup_prefill_concurrency_rejects_non_streaming_agentic_yaml(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(pydantic.ValidationError, match="streaming"):
        resolve_config(
            _cli(warmup_prefill_concurrency=4),
            _streaming_agentic_yaml(tmp_path, streaming=False),
        )


def test_warmup_prefill_concurrency_does_not_clobber_ignored_yaml_warmup_phase(
    tmp_path: pathlib.Path,
) -> None:
    """Under agentic_replay, the YAML warmup phase is ignored; a warmup prefill cap larger than its concurrency must still route to profiling."""
    path = tmp_path / "agentic_warmup_small_concurrency.yaml"
    path.write_text(
        _AGENTIC_WARMUP_PROFILING_YAML.replace(
            "    type: chat\n", "    type: chat\n    streaming: true\n"
        ).replace("    concurrency: 8\n", "    concurrency: 2\n", 1)
    )
    cfg = resolve_config(_cli(warmup_prefill_concurrency=8), path)
    assert _profiling_phase(cfg).agentic_warmup_prefill_concurrency == 8
    warmup = next(p for p in cfg.benchmark.phases if p.name == "warmup")
    assert warmup.prefill_concurrency is None


def test_warmup_prefill_above_warmup_request_cap_in_agentic_yaml_raises(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(
        pydantic.ValidationError, match="agentic_warmup_request_concurrency"
    ):
        resolve_config(
            _cli(warmup_request_concurrency=4, warmup_prefill_concurrency=8),
            _streaming_agentic_yaml(tmp_path),
        )


def test_warmup_prefill_concurrency_non_agentic_yaml_without_warmup_raises() -> None:
    with pytest.raises(ConfigurationError, match="--warmup-prefill-concurrency"):
        resolve_config(
            _cli(warmup_prefill_concurrency=4),
            TEMPLATES_DIR / "minimal.yaml",
        )


def test_warmup_prefill_paired_with_warmup_concurrency_on_agentic_yaml_with_warmup(
    tmp_path: pathlib.Path,
) -> None:
    """When paired with --warmup-concurrency on an agentic YAML with warmup:, the prefill cap routes to profiling and does not leak into warmup."""
    path = tmp_path / "agentic_warmup_pair.yaml"
    path.write_text(
        _AGENTIC_WARMUP_PROFILING_YAML.replace(
            "    type: chat\n", "    type: chat\n    streaming: true\n"
        ).replace("    concurrency: 8\n", "    concurrency: 2\n", 1)
    )
    cfg = resolve_config(_cli(warmup_prefill_concurrency=8, warmup_concurrency=4), path)
    assert _profiling_phase(cfg).agentic_warmup_prefill_concurrency == 8
    warmup = next(p for p in cfg.benchmark.phases if p.name == "warmup")
    assert warmup.concurrency == 4
    assert warmup.prefill_concurrency is None


@pytest.mark.parametrize("prefill_key", ["prefillConcurrency", "prefill_concurrency"])
def test_warmup_prefill_paired_with_lower_warmup_concurrency_drops_ignored_yaml_prefill(
    tmp_path: pathlib.Path, prefill_key: str
) -> None:
    """Lowering the ignored warmup's concurrency below its own YAML prefill cap must not fail validation when --warmup-prefill-concurrency replaces that cap."""
    path = tmp_path / "agentic_warmup_yaml_prefill.yaml"
    path.write_text(
        _AGENTIC_WARMUP_PROFILING_YAML.replace(
            "    type: chat\n", "    type: chat\n    streaming: true\n"
        ).replace(
            "    concurrency: 8\n",
            f"    concurrency: 8\n    {prefill_key}: 8\n",
            1,
        )
    )
    cfg = resolve_config(_cli(warmup_concurrency=4, warmup_prefill_concurrency=4), path)
    assert _profiling_phase(cfg).agentic_warmup_prefill_concurrency == 4
    warmup = next(p for p in cfg.benchmark.phases if p.name == "warmup")
    assert warmup.concurrency == 4
    assert warmup.prefill_concurrency is None


def test_warmup_prefill_paired_with_warmup_trigger_on_agentic_yaml_without_warmup(
    tmp_path: pathlib.Path,
) -> None:
    """When paired with --warmup-request-count (and even profiling --prefill-concurrency), the cap does not leak into the synthesized warmup phase."""
    path = tmp_path / "streaming_agentic_c64.yaml"
    path.write_text(
        _streaming_agentic_yaml(tmp_path)
        .read_text()
        .replace("    concurrency: 8\n", "    concurrency: 64\n")
    )
    cfg = resolve_config(
        _cli(
            warmup_request_count=10,
            warmup_prefill_concurrency=8,
            prefill_concurrency=16,
        ),
        path,
    )
    profiling = _profiling_phase(cfg)
    assert profiling.agentic_warmup_prefill_concurrency == 8
    assert profiling.prefill_concurrency == 16
    warmup = next(p for p in cfg.benchmark.phases if p.name == "warmup")
    assert warmup.requests == 10
    assert warmup.prefill_concurrency is None


def test_warmup_prefill_paired_with_orphan_warmup_concurrency_names_only_orphan(
    tmp_path: pathlib.Path,
) -> None:
    """Under agentic_replay without warmup:, --warmup-prefill-concurrency already routed to profiling, so ConfigurationError must name only --warmup-concurrency."""
    with pytest.raises(ConfigurationError) as exc_info:
        resolve_config(
            _cli(warmup_concurrency=4, warmup_prefill_concurrency=8),
            _streaming_agentic_yaml(tmp_path),
        )
    msg = str(exc_info.value)
    assert "--warmup-concurrency" in msg
    assert "--warmup-prefill-concurrency" not in msg


def test_warmup_request_cap_excludes_mirrored_prefill_on_ignored_warmup(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "agentic_warmup_prefill_mirror.yaml"
    path.write_text(
        _AGENTIC_WARMUP_PROFILING_YAML.replace(
            "    type: chat\n", "    type: chat\n    streaming: true\n"
        )
    )
    cfg = resolve_config(
        _cli(
            warmup_request_concurrency=4,
            warmup_concurrency=4,
            prefill_concurrency=32,
        ),
        path,
    )
    profiling = _profiling_phase(cfg)
    assert profiling.agentic_warmup_request_concurrency == 4
    assert profiling.prefill_concurrency == 32
    warmup = next(p for p in cfg.benchmark.phases if p.name == "warmup")
    assert warmup.concurrency == 4
    assert warmup.prefill_concurrency is None


@pytest.mark.parametrize(
    ("profiling_shape", "cli_flags"),
    [
        ("type: poisson\n    rate: 5", {}),
        ("type: concurrency", {"request_rate": 5.0}),
        (
            "type: concurrency\n    duration: 60\n    adaptiveScale: true\n"
            "    adaptiveSustainDuration: 10\n    adaptiveControlMax: 64\n"
            "    sla: {request_latency: {p95: {lt: 1000}}}",
            {},
        ),
    ],
    ids=["yaml-rate", "cli-rate", "adaptive-scale"],
)
def test_warmup_caps_kept_when_yaml_phase_opts_out_of_agentic_scenario(
    tmp_path: pathlib.Path, profiling_shape: str, cli_flags: dict[str, float]
) -> None:
    path = tmp_path / "agentic_scenario_own_timing.yaml"
    path.write_text(
        _AGENTIC_WARMUP_PROFILING_YAML.replace(
            "    type: chat\n", "    type: chat\n    streaming: true\n"
        )
        .replace("    timingMode: agentic_replay\n", "")
        .replace(
            "  profiling:\n    type: concurrency",
            f"  profiling:\n    {profiling_shape}",
        )
    )
    cfg = resolve_config(
        _cli(
            scenario="inferencex-agentx-mvp",
            unsafe_override=True,
            warmup_request_concurrency=6,
            warmup_prefill_concurrency=4,
            **cli_flags,
        ),
        path,
    )
    warmup = next(p for p in cfg.benchmark.phases if p.name == "warmup")
    assert warmup.prefill_concurrency == 4
    assert warmup.request_concurrency == 6
    profiling = _profiling_phase(cfg)
    assert profiling.agentic_warmup_prefill_concurrency is None
    assert profiling.agentic_warmup_request_concurrency is None


def test_warmup_caps_routed_when_adaptive_scale_is_quoted_false(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "agentic_scenario_adaptive_off.yaml"
    path.write_text(
        _AGENTIC_WARMUP_PROFILING_YAML.replace(
            "    type: chat\n", "    type: chat\n    streaming: true\n"
        ).replace("timingMode: agentic_replay", 'adaptiveScale: "false"')
    )
    cfg = resolve_config(
        _cli(
            scenario="inferencex-agentx-mvp",
            unsafe_override=True,
            warmup_prefill_concurrency=4,
        ),
        path,
    )
    assert _profiling_phase(cfg).agentic_warmup_prefill_concurrency == 4


@pytest.mark.parametrize("timing_mode_spelling", ["AGENTIC_REPLAY", "agentic-replay"])
def test_warmup_prefill_routes_for_case_and_hyphen_timing_mode_spellings(
    tmp_path: pathlib.Path, timing_mode_spelling: str
) -> None:
    """YAML timingMode accepts ExtensibleStrEnum spellings (case/hyphen variants); warmup cap routing must match them too."""
    cfg = resolve_config(
        _cli(warmup_prefill_concurrency=4),
        _streaming_agentic_yaml(tmp_path, timing_mode=timing_mode_spelling),
    )
    assert _profiling_phase(cfg).agentic_warmup_prefill_concurrency == 4


def test_non_string_yaml_scenario_skips_scenario_is_agentic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-string benchmark.scenario must not be passed to scenario_is_agentic during warmup cap routing."""
    from aiperf.config.flags import _converter_profiling
    from aiperf.config.flags.resolver import _merge_overrides_into_envelope

    called = False

    def _fail_if_called(scenario):  # noqa: ANN001
        nonlocal called
        called = True
        raise AssertionError(f"scenario_is_agentic called with {scenario!r}")

    monkeypatch.setattr(_converter_profiling, "scenario_is_agentic", _fail_if_called)
    with pytest.raises(ConfigurationError, match="--warmup-prefill-concurrency"):
        _merge_overrides_into_envelope(
            {
                "benchmark": {
                    "scenario": 123,
                    "phases": [{"name": "profiling", "type": "concurrency"}],
                }
            },
            None,
            _cli(warmup_prefill_concurrency=4),
            dataset_type="synthetic",
            dataset_format=None,
        )
    assert not called


def test_invalid_yaml_scenario_without_warmup_cap_skips_scenario_is_agentic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without warmup cap flags, resolver must not call scenario_is_agentic on an unrelated invalid benchmark.scenario."""
    from aiperf.config.flags import _converter_profiling
    from aiperf.config.flags.resolver import _merge_overrides_into_envelope

    called = False

    def _fail_if_called(scenario):  # noqa: ANN001
        nonlocal called
        called = True
        raise AssertionError(f"scenario_is_agentic called with {scenario!r}")

    monkeypatch.setattr(_converter_profiling, "scenario_is_agentic", _fail_if_called)
    merged = _merge_overrides_into_envelope(
        {
            "benchmark": {
                "scenario": "nonexistent-scenario",
                "phases": [{"name": "profiling", "type": "concurrency"}],
            }
        },
        None,
        _cli(concurrency=4),
        dataset_type="synthetic",
        dataset_format=None,
    )
    assert not called
    assert merged.scenario_decision.agentic_replay is False


def test_cli_scenario_override_applies_before_preliminary_yaml_validation(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "yaml_warmup_prefill_no_streaming.yaml"
    path.write_text(
        _AGENTIC_PROFILING_YAML.replace(
            "    timingMode: agentic_replay\n",
            "    timingMode: agentic_replay\n    agenticWarmupPrefillConcurrency: 2\n",
        )
    )
    cfg = resolve_config(_cli(scenario="inferencex-agentx-mvp"), path)
    assert cfg.benchmark.scenario == "inferencex-agentx-mvp"
    assert _profiling_phase(cfg).agentic_warmup_prefill_concurrency == 2


def test_cli_scenario_override_replaces_unknown_yaml_scenario(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "unknown_yaml_scenario.yaml"
    path.write_text(
        _AGENTIC_PROFILING_YAML.replace(
            "benchmark:\n", "benchmark:\n  scenario: nonexistent-scenario\n", 1
        )
    )
    cfg = resolve_config(_cli(scenario="inferencex-agentx-mvp"), path)
    assert cfg.benchmark.scenario == "inferencex-agentx-mvp"


def test_yaml_agentic_warmup_prefill_rejected_on_non_agentic_run(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(pydantic.ValidationError, match="agentic_replay run"):
        resolve_config(
            CLIConfig(),
            _streaming_agentic_yaml(
                tmp_path,
                timing_mode="request_rate",
                extra_phase_yaml="    agenticWarmupPrefillConcurrency: 4\n",
            ),
        )


def test_yaml_agentic_warmup_prefill_rejected_on_declared_warmup_phase(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "cap_on_warmup_phase.yaml"
    path.write_text(
        _AGENTIC_WARMUP_PROFILING_YAML.replace(
            "    type: chat\n", "    type: chat\n    streaming: true\n"
        ).replace(
            "    concurrency: 8\n",
            "    concurrency: 8\n    agenticWarmupPrefillConcurrency: 4\n",
            1,
        )
    )
    with pytest.raises(pydantic.ValidationError, match="Phase 'warmup'"):
        resolve_config(CLIConfig(), path)


def test_warmup_prefill_rejected_when_sweep_leaves_agentic_replay(
    tmp_path: pathlib.Path,
) -> None:
    """The cap is routed once, from the default timing mode, so a variation that
    switches to another mode must fail instead of running its warmup uncapped."""
    path = tmp_path / "timing_mode_sweep.yaml"
    path.write_text(
        "variables:\n  mode: agentic_replay\n"
        "sweep:\n  type: grid\n  parameters:\n"
        "    variables.mode: [agentic_replay, request_rate]\n"
        + _AGENTIC_WARMUP_PROFILING_YAML.replace(
            "    type: chat\n", "    type: chat\n    streaming: true\n"
        ).replace("timingMode: agentic_replay", 'timingMode: "{{ mode }}"')
    )
    cfg = resolve_config(_cli(warmup_prefill_concurrency=4), path)
    with pytest.raises(pydantic.ValidationError, match="--warmup-prefill-concurrency"):
        build_benchmark_plan(cfg)


@pytest.mark.parametrize(
    "profiling_shape",
    [
        "type: poisson\n    rate: 5\n    agenticWarmupPrefillConcurrency: 4",
        "type: concurrency\n    duration: 60\n    adaptiveScale: true\n"
        "    adaptiveSustainDuration: 10\n    adaptiveControlMax: 64\n"
        "    sla: {request_latency: {p95: {lt: 1000}}}\n"
        "    agenticWarmupPrefillConcurrency: 4",
    ],
    ids=["yaml-rate", "adaptive-scale"],
)  # fmt: skip
def test_yaml_agentic_warmup_prefill_rejected_when_scenario_phase_opts_out(
    tmp_path: pathlib.Path, profiling_shape: str
) -> None:
    path = tmp_path / "scenario_opt_out_cap.yaml"
    path.write_text(
        _AGENTIC_PROFILING_YAML.replace(
            "benchmark:\n",
            "benchmark:\n  scenario: inferencex-agentx-mvp\n  unsafeOverride: true\n",
            1,
        )
        .replace("    type: chat\n", "    type: chat\n    streaming: true\n")
        .replace("    timingMode: agentic_replay\n", "")
        .replace("    type: concurrency", f"    {profiling_shape}")
    )
    with pytest.raises(pydantic.ValidationError, match="agentic_replay run"):
        resolve_config(CLIConfig(), path)
