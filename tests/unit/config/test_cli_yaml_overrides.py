# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for explicit CLI overlays on Config-v2 YAML."""

from __future__ import annotations

import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from pytest import param

from aiperf.config import AIPerfConfig
from aiperf.config.flags import CLIConfig
from aiperf.config.flags.converter import convert_cli_to_aiperf
from aiperf.config.flags.resolver import resolve_config
from aiperf.config.loader.errors import ConfigurationError
from aiperf.config.loader.plan import build_benchmark_plan
from aiperf.plugin.enums import EndpointType, PhaseType

_BASE_YAML = textwrap.dedent("""\
randomSeed: 91
benchmark:
  models:
    strategy: round_robin
    items:
      - name: yaml-model
  endpoint:
    urls: [http://localhost:8000]
    headers: {X-Base: yaml}
    extra: {temperature: 0.2}
    resetKvCache: {path: /yaml-reset}
  datasets:
    - name: workload
      type: synthetic
      entries: 77
      prompts:
        isl: {mean: 128, stddev: 7}
        osl: {mean: 32}
        batchSize: 4
  phases:
    - name: measured
      kind: profiling
      type: poisson
      requests: 20
      rate: 2
      rateRamp: {duration: 9}
      cancellation: {rate: 3, delay: 4}
  slos: {request_latency: 500}
  networkLatency: {enabled: false, pingInterval: 8}
  otel:
    metricsUrl: http://collector:4318/v1/metrics
    streamMetricsEnabled: true
    streamTimingEnabled: true
  mlflow:
    trackingUri: http://mlflow:5000
    experiment: yaml-experiment
""")


@pytest.fixture()
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "base.yaml"
    path.write_text(_BASE_YAML, encoding="utf-8")
    return path


def test_omitted_cli_defaults_preserve_yaml(config_file: Path) -> None:
    config = resolve_config(CLIConfig(), config_file)

    phase = config.benchmark.phases[0]
    dataset = config.benchmark.datasets[0]
    assert config.random_seed == 91
    assert config.benchmark.models.strategy == "round_robin"
    assert config.benchmark.endpoint.headers == {"X-Base": "yaml"}
    assert dataset.entries == 77
    assert dataset.prompts.isl.mean == 128
    assert dataset.prompts.batch_size == 4
    assert phase.rate == 2
    assert phase.rate_ramp.duration == 9


@pytest.mark.parametrize(
    "cli,assertion",
    [
        param(CLIConfig(random_seed=0), lambda c: c.random_seed == 0, id="random-seed-zero"),
        param(
            CLIConfig(headers=[]),
            lambda c: c.benchmark.endpoint.headers == {},
            id="empty-headers-clear-yaml",
        ),
        param(
            CLIConfig(extra_inputs=[]),
            lambda c: c.benchmark.endpoint.extra == {},
            id="empty-extra-clears-yaml",
        ),
        param(
            CLIConfig(reset_kv_cache=False),
            lambda c: c.benchmark.endpoint.reset_kv_cache is None,
            id="explicit-false-disables-reset",
        ),
        param(
            CLIConfig(goodput={"request_latency": 125}),
            lambda c: c.benchmark.slos == {"request_latency": 125.0},
            id="goodput-slos",
        ),
        param(
            CLIConfig(network_latency_mean=12.5),
            lambda c: c.benchmark.network_latency.enabled
            and c.benchmark.network_latency.mean_ms == 12.5,
            id="network-latency",
        ),
        param(
            CLIConfig(stream=["metrics"]),
            lambda c: c.benchmark.otel.metrics_url
            == "http://collector:4318/v1/metrics"
            and c.benchmark.otel.stream_metrics_enabled
            and not c.benchmark.otel.stream_timing_enabled,
            id="otel-secondary-uses-yaml-primary",
        ),
        param(
            CLIConfig(mlflow_run_name="cli-run"),
            lambda c: c.benchmark.mlflow.tracking_uri == "http://mlflow:5000"
            and c.benchmark.mlflow.run_name == "cli-run",
            id="mlflow-secondary-uses-yaml-primary",
        ),
    ],
)  # fmt: skip
def test_explicit_cli_value_overrides_yaml(
    config_file: Path, cli: CLIConfig, assertion: Callable[[Any], bool]
) -> None:
    config = resolve_config(cli, config_file)

    assert assertion(config)


def test_model_strategy_overrides_yaml_models_without_cli_model_names(
    config_file: Path,
) -> None:
    config = resolve_config(CLIConfig(model_selection_strategy="random"), config_file)

    assert config.benchmark.models.strategy == "random"


def test_per_chunk_usage_uses_yaml_endpoint_prerequisites(config_file: Path) -> None:
    content = _BASE_YAML.replace(
        "    urls: [http://localhost:8000]",
        "    urls: [http://localhost:8000]\n    streaming: true\n"
        "    useServerTokenCount: true",
    )
    config_file.write_text(content, encoding="utf-8")

    config = resolve_config(CLIConfig(per_chunk_usage=True), config_file)

    assert config.benchmark.endpoint.per_chunk_usage


def test_per_chunk_usage_without_endpoint_prerequisites_is_rejected(
    config_file: Path,
) -> None:
    with pytest.raises(ValueError, match="per-chunk-usage"):
        resolve_config(CLIConfig(per_chunk_usage=True), config_file)


def test_dataset_modifiers_merge_without_cli_defaults(config_file: Path) -> None:
    config = resolve_config(
        CLIConfig(prompt_input_tokens_mean=256, prompt_output_tokens_mean=64),
        config_file,
    )

    dataset = config.benchmark.datasets[0]
    assert dataset.name == "workload"
    assert dataset.entries == 77
    assert dataset.prompts.isl.mean == 256
    assert dataset.prompts.isl.stddev == 7
    assert dataset.prompts.osl.mean == 64
    assert dataset.prompts.batch_size == 4


def test_dataset_source_flag_does_not_replace_yaml_dataset_type(
    config_file: Path, tmp_path: Path
) -> None:
    input_path = tmp_path / "input.jsonl"
    input_path.write_text('{"text":"hello"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="applies to a file dataset"):
        resolve_config(CLIConfig(input_file=str(input_path)), config_file)


def test_phase_shape_overrides_target_unique_profiling_phase(
    config_file: Path,
) -> None:
    config = resolve_config(
        CLIConfig(
            request_rate=7,
            arrival_pattern="gamma",
            arrival_smoothness=0.8,
            request_rate_ramp_duration=3,
            request_cancellation_delay=1.5,
        ),
        config_file,
    )

    phase = config.benchmark.phases[0]
    assert phase.type == PhaseType.GAMMA
    assert phase.rate == 7
    assert phase.smoothness == 0.8
    assert phase.rate_ramp.duration == 3
    assert phase.cancellation.rate == 3
    assert phase.cancellation.delay == 1.5


def test_phase_type_switch_removes_incompatible_camel_case_yaml(
    config_file: Path,
) -> None:
    config = resolve_config(CLIConfig(fixed_schedule=True), config_file)

    phase = config.benchmark.phases[0]
    assert phase.type == PhaseType.FIXED_SCHEDULE
    assert not hasattr(phase, "rate")
    assert not hasattr(phase, "rate_ramp")


def test_phase_override_rejects_multiple_profiling_targets(
    config_file: Path,
) -> None:
    content = _BASE_YAML.replace(
        "  slos: {request_latency: 500}",
        "    - name: measured_two\n"
        "      kind: profiling\n"
        "      type: concurrency\n"
        "      requests: 2\n"
        "      concurrency: 1\n"
        "  slos: {request_latency: 500}",
    )
    config_file.write_text(content, encoding="utf-8")

    with pytest.raises(ConfigurationError, match="2 profiling phases"):
        resolve_config(CLIConfig(request_count=5), config_file)


def test_dataset_and_phase_overrides_update_raw_jinja_envelope(
    config_file: Path,
) -> None:
    config = resolve_config(
        CLIConfig(prompt_input_tokens_mean=256, request_count=5), config_file
    )

    assert config._raw_envelope is not None
    raw_benchmark = config._raw_envelope["benchmark"]
    assert raw_benchmark["datasets"][0]["prompts"]["isl"]["mean"] == 256
    assert raw_benchmark["phases"][0]["requests"] == 5


def test_dataset_override_uses_rendered_type_and_replays_to_raw_envelope(
    config_file: Path,
) -> None:
    content = _BASE_YAML.replace(
        "randomSeed: 91",
        "variables:\n  dataset_type: public\nrandomSeed: 91",
    ).replace(
        "      type: synthetic\n      entries: 77\n"
        "      prompts:\n"
        "        isl: {mean: 128, stddev: 7}\n"
        "        osl: {mean: 32}\n"
        "        batchSize: 4\n",
        "      type: '{{ dataset_type }}'\n      dataset: sharegpt\n",
    )
    config_file.write_text(content, encoding="utf-8")

    config = resolve_config(CLIConfig(dataset_filters=["language=en"]), config_file)

    assert config.benchmark.datasets[0].type == "public"
    assert config.benchmark.datasets[0].filters == {"language": "en"}
    assert config._raw_envelope is not None
    assert config._raw_envelope["benchmark"]["datasets"][0]["type"] == (
        "{{ dataset_type }}"
    )
    assert config._raw_envelope["benchmark"]["datasets"][0]["filters"] == {
        "language": "en"
    }


def test_warmup_override_uses_rendered_phase_name_and_replays_to_raw_envelope(
    config_file: Path,
) -> None:
    """A Jinja-templated phase ``name`` must not change which phase is targeted.

    The rendered envelope resolves ``{{ phase_name }}`` to ``warmup`` and the
    raw pre-Jinja envelope does not, so re-deriving the phase kind per envelope
    lands the override on the validated config only, leaving the sweep-time raw
    envelope without it.
    """
    content = _BASE_YAML.replace(
        "randomSeed: 91",
        "variables:\n  phase_name: warmup\nrandomSeed: 91",
    ).replace(
        "  phases:\n    - name: measured\n",
        "  phases:\n"
        "    - name: '{{ phase_name }}'\n"
        "      type: concurrency\n"
        "      concurrency: 2\n"
        "      requests: 3\n"
        "      excludeFromResults: true\n"
        "    - name: measured\n",
    )
    config_file.write_text(content, encoding="utf-8")

    config = resolve_config(CLIConfig(warmup_request_count=7), config_file)

    warmup = config.benchmark.phases[0]
    assert warmup.name == "warmup"
    assert warmup.requests == 7
    assert len(config.benchmark.phases) == 2

    assert config._raw_envelope is not None
    raw_phases = config._raw_envelope["benchmark"]["phases"]
    assert len(raw_phases) == 2
    assert raw_phases[0]["name"] == "{{ phase_name }}"
    assert raw_phases[0]["requests"] == 7


def test_magic_list_retarget_keys_each_envelope_by_its_own_dataset_name(
    config_file: Path,
) -> None:
    """A templated dataset ``name`` must retarget per envelope, not once.

    ``_retarget_dataset_magic_lists`` rewrites a CLI magic list's
    ``datasets.main.*`` sweep parameter onto the config's actual dataset name.
    Unlike the phase-identity and dataset-``type`` decisions, this one must NOT
    be decided once on the rendered pass and replayed: ``build_benchmark_plan``
    pops ``sweep`` off the *pre-Jinja* envelope and resolves each parameter path
    against that same pre-Jinja benchmark subtree *before* per-variation
    rendering, so the raw pass' key has to match the raw (still-templated)
    dataset name. Replaying the rendered name here would make the path resolve
    against ``{{ dataset_name }}`` and raise "no entry named ... found".
    """
    content = _BASE_YAML.replace(
        "randomSeed: 91",
        "variables:\n  dataset_name: workload\nrandomSeed: 91",
    ).replace("    - name: workload\n", "    - name: '{{ dataset_name }}'\n")
    config_file.write_text(content, encoding="utf-8")

    config = resolve_config(CLIConfig(prompt_input_tokens_mean=[128, 256]), config_file)

    assert config.sweep is not None
    assert config.sweep.parameters == {"datasets.workload.prompts.isl.mean": [128, 256]}
    assert config._raw_envelope is not None
    assert config._raw_envelope["benchmark"]["datasets"][0]["name"] == (
        "{{ dataset_name }}"
    )
    assert config._raw_envelope["sweep"]["parameters"] == {
        "datasets.{{ dataset_name }}.prompts.isl.mean": [128, 256]
    }

    from aiperf.config.loader.plan import build_benchmark_plan

    plan = build_benchmark_plan(config)
    assert [
        (variant.datasets[0].name, variant.datasets[0].prompts.isl.mean)
        for variant in plan.configs
    ] == [("workload", 128), ("workload", 256)]


# =============================================================================
# Control hooks: a bare boolean flag enables without wiping YAML sub-fields
# =============================================================================


def test_bare_reset_kv_cache_flag_preserves_yaml_sub_fields(
    config_file: Path,
) -> None:
    """A bare ``--reset-kv-cache`` must enable the hook, not reset its path."""
    content = _BASE_YAML.replace(
        "    resetKvCache: {path: /yaml-reset}",
        "    resetKvCache: {path: /my_custom_reset, timeoutSeconds: 90}",
    )
    config_file.write_text(content, encoding="utf-8")

    config = resolve_config(CLIConfig(reset_kv_cache=True), config_file)

    reset = config.benchmark.endpoint.reset_kv_cache
    assert reset is not None
    assert reset.path == "/my_custom_reset"
    assert reset.timeout_seconds == 90


def test_bare_reset_kv_cache_flag_enables_without_yaml_section(
    config_file: Path,
) -> None:
    content = _BASE_YAML.replace("    resetKvCache: {path: /yaml-reset}\n", "")
    config_file.write_text(content, encoding="utf-8")

    config = resolve_config(CLIConfig(reset_kv_cache=True), config_file)

    assert config.benchmark.endpoint.reset_kv_cache is not None


def test_reset_kv_cache_sub_field_flag_still_overrides_yaml(
    config_file: Path,
) -> None:
    content = _BASE_YAML.replace(
        "    resetKvCache: {path: /yaml-reset}",
        "    resetKvCache: {path: /my_custom_reset, timeoutSeconds: 90}",
    )
    config_file.write_text(content, encoding="utf-8")

    config = resolve_config(
        CLIConfig(reset_kv_cache=True, reset_kv_cache_path="/cli-reset"), config_file
    )

    reset = config.benchmark.endpoint.reset_kv_cache
    assert reset is not None
    assert reset.path == "/cli-reset"
    assert reset.timeout_seconds == 90


def test_bare_server_profiler_flag_preserves_yaml_sub_fields(
    config_file: Path,
) -> None:
    content = _BASE_YAML.replace(
        "    resetKvCache: {path: /yaml-reset}",
        "    serverProfiler: {startPath: /prof_on, stopPath: /prof_off, "
        "timeoutSeconds: 45}",
    )
    config_file.write_text(content, encoding="utf-8")

    config = resolve_config(CLIConfig(server_profiler=True), config_file)

    profiler = config.benchmark.endpoint.server_profiler
    assert profiler is not None
    assert profiler.start_path == "/prof_on"
    assert profiler.stop_path == "/prof_off"
    assert profiler.timeout_seconds == 45


def test_explicitly_empty_headers_still_clear_yaml(config_file: Path) -> None:
    """The empty-dict-replaces rule stays intact for collection flags."""
    config = resolve_config(CLIConfig(headers=[]), config_file)

    assert config.benchmark.endpoint.headers == {}


# =============================================================================
# user_centric phase preservation
# =============================================================================

_USER_CENTRIC_YAML = _BASE_YAML.replace(
    "      type: poisson\n      requests: 20\n      rate: 2\n",
    "      type: user_centric\n      duration: 120\n      rate: 1.0\n      users: 30\n",
)


@pytest.fixture()
def user_centric_config_file(tmp_path: Path) -> Path:
    path = tmp_path / "user_centric.yaml"
    path.write_text(_USER_CENTRIC_YAML, encoding="utf-8")
    return path


def test_request_rate_preserves_yaml_user_centric_phase(
    user_centric_config_file: Path,
) -> None:
    config = resolve_config(CLIConfig(request_rate=50.0), user_centric_config_file)

    phase = config.benchmark.phases[0]
    assert phase.type == PhaseType.USER_CENTRIC
    assert phase.rate == 50.0
    assert phase.users == 30
    assert phase.duration == 120


def test_arrival_pattern_on_user_centric_phase_is_rejected(
    user_centric_config_file: Path,
) -> None:
    with pytest.raises(ConfigurationError, match="user_centric"):
        resolve_config(
            CLIConfig(request_rate=9.0, arrival_pattern="gamma"),
            user_centric_config_file,
        )


def test_arrival_pattern_uses_existing_yaml_rate(config_file: Path) -> None:
    config = resolve_config(CLIConfig(arrival_pattern="constant"), config_file)

    phase = config.benchmark.phases[0]
    assert phase.type == PhaseType.CONSTANT
    assert phase.rate == 2


def test_arrival_smoothness_on_user_centric_phase_is_rejected(
    user_centric_config_file: Path,
) -> None:
    with pytest.raises(ConfigurationError, match="user_centric"):
        resolve_config(CLIConfig(arrival_smoothness=0.5), user_centric_config_file)


def test_request_rate_on_non_user_centric_yaml_phase_is_unchanged(
    config_file: Path,
) -> None:
    """Only an existing user_centric phase is protected."""
    config = resolve_config(CLIConfig(request_rate=50.0), config_file)

    phase = config.benchmark.phases[0]
    assert phase.type == PhaseType.POISSON
    assert phase.rate == 50.0


def test_request_rate_on_concurrency_yaml_phase_becomes_poisson(
    config_file: Path,
) -> None:
    content = _BASE_YAML.replace(
        "      type: poisson\n      requests: 20\n      rate: 2\n"
        "      rateRamp: {duration: 9}\n",
        "      type: concurrency\n      requests: 20\n      concurrency: 4\n",
    )
    config_file.write_text(content, encoding="utf-8")

    config = resolve_config(CLIConfig(request_rate=50.0), config_file)

    phase = config.benchmark.phases[0]
    assert phase.type == PhaseType.POISSON
    assert phase.rate == 50.0


# =============================================================================
# M4 pin: --num-conversations writes the `sessions` stop condition
# =============================================================================


def test_num_conversations_writes_sessions_stop_condition(config_file: Path) -> None:
    """Intended CLI parity: --num-conversations also bounds the phase."""
    config = resolve_config(CLIConfig(conversation_num=9), config_file)

    assert config.benchmark.phases[0].sessions == 9
    assert config.benchmark.datasets[0].entries == 9


def test_pure_cli_request_rate_still_builds_open_loop_phase() -> None:
    """No YAML phase to protect: --request-rate keeps its open-loop meaning."""
    from aiperf.config.flags.converter import convert_cli_to_aiperf

    config = convert_cli_to_aiperf(
        CLIConfig(
            url="http://localhost:8000",
            model_names=["m"],
            request_rate=50.0,
            request_count=10,
        )
    )

    phase = config.benchmark.phases[-1]
    assert phase.type == PhaseType.POISSON
    assert phase.rate == 50.0
    assert not hasattr(phase, "users")


def test_pure_cli_arrival_pattern_still_builds_open_loop_phase() -> None:
    from aiperf.config.flags.converter import convert_cli_to_aiperf

    config = convert_cli_to_aiperf(
        CLIConfig(
            url="http://localhost:8000",
            model_names=["m"],
            request_rate=50.0,
            arrival_pattern="gamma",
            request_count=10,
        )
    )

    phase = config.benchmark.phases[-1]
    assert phase.type == PhaseType.GAMMA
    assert phase.rate == 50.0


def test_pure_cli_user_centric_rate_still_builds_user_centric_phase() -> None:
    from aiperf.config.flags.converter import convert_cli_to_aiperf

    config = convert_cli_to_aiperf(
        CLIConfig(
            url="http://localhost:8000",
            model_names=["m"],
            user_centric_rate=5.0,
            num_users=3,
            conversation_turn_mean=2,
            request_count=10,
        )
    )

    phase = config.benchmark.phases[-1]
    assert phase.type == PhaseType.USER_CENTRIC
    assert phase.users == 3
    assert phase.rate == 5.0


_MEASURED_PHASE_BLOCK = (
    "  phases:\n"
    "    - name: measured\n"
    "      kind: profiling\n"
    "      type: poisson\n"
    "      requests: 20\n"
    "      rate: 2\n"
    "      rateRamp: {duration: 9}\n"
    "      cancellation: {rate: 3, delay: 4}\n"
)


def _write_phases(config_file: Path, phases_block: str) -> None:
    content = _BASE_YAML.replace(_MEASURED_PHASE_BLOCK, phases_block)
    assert content != _BASE_YAML
    config_file.write_text(content, encoding="utf-8")


def test_yaml_warmup_request_concurrency_survives_cli_request_concurrency(
    config_file: Path,
) -> None:
    """--request-concurrency targets profiling; a YAML warmup keeps its own cap."""
    _write_phases(
        config_file,
        "  phases:\n"
        "    - name: warmup\n"
        "      kind: warmup\n"
        "      type: concurrency\n"
        "      concurrency: 2\n"
        "      requests: 3\n"
        "      excludeFromResults: true\n"
        "      requestConcurrency: 4\n"
        "    - name: profiling\n"
        "      kind: profiling\n"
        "      type: concurrency\n"
        "      concurrency: 16\n"
        "      requests: 20\n",
    )

    config = resolve_config(
        CLIConfig(warmup_duration=20, request_concurrency=8), config_file
    )

    phases = {phase.name: phase for phase in config.benchmark.phases}
    assert phases["warmup"].request_concurrency == 4
    assert phases["profiling"].request_concurrency == 8


def test_yaml_two_profiling_phases_warmup_request_concurrency_targets_warmup(
    config_file: Path,
) -> None:
    """--warmup-request-concurrency alone must not require a unique profiling phase."""
    _write_phases(
        config_file,
        "  phases:\n"
        "    - name: warmup\n"
        "      kind: warmup\n"
        "      type: concurrency\n"
        "      concurrency: 2\n"
        "      requests: 3\n"
        "      excludeFromResults: true\n"
        "    - name: profiling-a\n"
        "      kind: profiling\n"
        "      type: concurrency\n"
        "      concurrency: 4\n"
        "      requests: 10\n"
        "    - name: profiling-b\n"
        "      kind: profiling\n"
        "      type: concurrency\n"
        "      concurrency: 8\n"
        "      requests: 10\n",
    )

    config = resolve_config(CLIConfig(warmup_request_concurrency=8), config_file)

    phases = {phase.name: phase for phase in config.benchmark.phases}
    assert phases["warmup"].request_concurrency == 8
    assert phases["profiling-a"].request_concurrency is None
    assert phases["profiling-b"].request_concurrency is None


_STREAMING_BASE_YAML = _BASE_YAML.replace(
    "  endpoint:\n", "  endpoint:\n    streaming: true\n"
)
_YAML_WARMUP_CAPPED_PHASES = (
    "  phases:\n"
    "    - name: warmup\n"
    "      kind: warmup\n"
    "      type: concurrency\n"
    "      concurrency: 4\n"
    "      requests: 3\n"
    "      excludeFromResults: true\n"
    "      requestConcurrency: 4\n"
    "    - name: profiling\n"
    "      kind: profiling\n"
    "      type: concurrency\n"
    "      concurrency: 16\n"
    "      requests: 20\n"
)


def _write_streaming_capped_warmup(config_file: Path) -> None:
    content = _STREAMING_BASE_YAML.replace(
        _MEASURED_PHASE_BLOCK, _YAML_WARMUP_CAPPED_PHASES
    )
    assert content != _STREAMING_BASE_YAML
    config_file.write_text(content, encoding="utf-8")


def test_mirrored_profiling_prefill_leaves_yaml_warmup_caps_intact(
    config_file: Path,
) -> None:
    """A mirrored --prefill-concurrency is not applied to a YAML warmup that declares a request cap."""
    _write_streaming_capped_warmup(config_file)

    config = resolve_config(
        CLIConfig(warmup_duration=20, request_concurrency=8, prefill_concurrency=8),
        config_file,
    )

    phases = {phase.name: phase for phase in config.benchmark.phases}
    assert phases["warmup"].request_concurrency == 4
    assert phases["warmup"].prefill_concurrency is None
    assert phases["profiling"].request_concurrency == 8
    assert phases["profiling"].prefill_concurrency == 8


def test_mirrored_profiling_prefill_keeps_yaml_warmup_prefill_with_request_cap(
    config_file: Path,
) -> None:
    """A YAML warmup's own prefill cap survives a mirrored --prefill-concurrency."""
    content = _STREAMING_BASE_YAML.replace(
        _MEASURED_PHASE_BLOCK,
        _YAML_WARMUP_CAPPED_PHASES.replace(
            "      requestConcurrency: 4\n",
            "      requestConcurrency: 4\n      prefillConcurrency: 2\n",
        ),
    )
    config_file.write_text(content, encoding="utf-8")

    config = resolve_config(
        CLIConfig(warmup_duration=20, request_concurrency=8, prefill_concurrency=8),
        config_file,
    )

    phases = {phase.name: phase for phase in config.benchmark.phases}
    assert phases["warmup"].request_concurrency == 4
    assert phases["warmup"].prefill_concurrency == 2
    assert phases["profiling"].prefill_concurrency == 8


def test_mirrored_profiling_prefill_clamps_to_warmup_request_concurrency_override(
    config_file: Path,
) -> None:
    """An explicit --warmup-request-concurrency keeps the prefill mirror, clamped to that cap."""
    _write_streaming_capped_warmup(config_file)

    config = resolve_config(
        CLIConfig(
            warmup_duration=20,
            warmup_request_concurrency=2,
            request_concurrency=8,
            prefill_concurrency=8,
        ),
        config_file,
    )

    phases = {phase.name: phase for phase in config.benchmark.phases}
    assert phases["warmup"].request_concurrency == 2
    assert phases["warmup"].prefill_concurrency == 2
    assert phases["profiling"].prefill_concurrency == 8


def test_mirrored_profiling_prefill_skips_templated_yaml_warmup_request_cap(
    config_file: Path,
) -> None:
    """A templated YAML warmup cap decides the prefill mirror the same way in both passes."""
    content = _STREAMING_BASE_YAML.replace(
        _MEASURED_PHASE_BLOCK,
        _YAML_WARMUP_CAPPED_PHASES.replace(
            "      requestConcurrency: 4\n",
            '      requestConcurrency: "{{ cap }}"\n',
        ),
    ).replace("randomSeed: 91", "variables:\n  cap: 4\nrandomSeed: 91")
    config_file.write_text(content, encoding="utf-8")

    config = resolve_config(
        CLIConfig(warmup_duration=20, request_concurrency=8, prefill_concurrency=8),
        config_file,
    )

    phases = {phase.name: phase for phase in config.benchmark.phases}
    assert phases["warmup"].request_concurrency == 4
    assert phases["warmup"].prefill_concurrency is None
    assert phases["profiling"].prefill_concurrency == 8


def test_explicit_warmup_prefill_above_yaml_warmup_request_concurrency_raises(
    config_file: Path,
) -> None:
    """An explicit --warmup-prefill-concurrency is not clamped; validation rejects it."""
    _write_streaming_capped_warmup(config_file)

    with pytest.raises(ValidationError, match="prefill_concurrency"):
        resolve_config(
            CLIConfig(
                warmup_duration=20,
                prefill_concurrency=8,
                warmup_prefill_concurrency=8,
            ),
            config_file,
        )


def test_warmup_prefill_list_clamped_by_warmup_request_concurrency_override_on_yaml_warmup(
    config_file: Path,
) -> None:
    """--prefill-concurrency 2,4 with --warmup-request-concurrency 3 sweeps the YAML warmup's prefill as [2, 3]."""
    from aiperf.config.loader.plan import build_benchmark_plan

    _write_streaming_capped_warmup(config_file)

    config = resolve_config(
        CLIConfig(
            warmup_duration=20,
            warmup_request_concurrency=3,
            prefill_concurrency="2,4",
        ),
        config_file,
    )

    assert config.sweep.parameters["phases.warmup.prefill_concurrency"] == [2, 3]
    per_variation = sorted(
        (
            next(p.prefill_concurrency for p in c.phases if p.name == "warmup"),
            next(p.prefill_concurrency for p in c.phases if p.name == "profiling"),
        )
        for c in build_benchmark_plan(config).configs
    )
    assert per_variation == [(2, 2), (2, 4), (3, 2), (3, 4)]


_PROFILING_ONLY_PHASES = (
    "  phases:\n"
    + _YAML_WARMUP_CAPPED_PHASES[
        _YAML_WARMUP_CAPPED_PHASES.index("    - name: profiling\n") :
    ]
)
_ZIP_SWEEP_BLOCK = (
    "sweep:\n"
    "  type: zip\n"
    "  parameters:\n"
    "    phases.profiling.concurrency: [8, 16, 32]\n"
)


@pytest.mark.parametrize(
    ("phases_yaml", "warmup_flags"),
    [
        param(_YAML_WARMUP_CAPPED_PHASES, {}, id="yaml-declared-warmup"),
        param(_PROFILING_ONLY_PHASES, {"warmup_request_count": 5, "warmup_concurrency": 8}, id="cli-triggered-warmup"),
    ],
)  # fmt: skip
def test_clamped_warmup_prefill_list_keeps_length_under_yaml_zip_sweep(
    config_file: Path, phases_yaml: str, warmup_flags: dict[str, int]
) -> None:
    """The file's sweep.type decides whether the clamp may drop duplicates.

    --sweep-type is rejected when the file declares a sweep, so it stays "grid"
    here. Deduplicating [2, 4, 4] would leave the zip axes with unequal lengths.
    """
    from aiperf.config.loader.plan import build_benchmark_plan

    content = _STREAMING_BASE_YAML.replace(_MEASURED_PHASE_BLOCK, phases_yaml)
    config_file.write_text(content + _ZIP_SWEEP_BLOCK, encoding="utf-8")

    config = resolve_config(
        CLIConfig(
            prefill_concurrency="2,4,8", warmup_request_concurrency=4, **warmup_flags
        ),
        config_file,
    )

    prefills = [
        {p.name: p.prefill_concurrency for p in c.phases}
        for c in build_benchmark_plan(config).configs
    ]
    assert [(p["warmup"], p["profiling"]) for p in prefills] == [(2, 2), (4, 4), (4, 8)]


def test_template_endpoint_cli_extra_inputs_builds_template_and_preserves_yaml_extra(
    config_file: Path, tmp_path: Path
) -> None:
    template_file = tmp_path / "payload.j2"
    template_file.write_text('{"prompt": {{ text|tojson }}}', encoding="utf-8")

    config = resolve_config(
        CLIConfig(
            endpoint_type="template",
            extra_inputs=[
                f"payload_template:{template_file}",
                "response_field:output.text",
            ],
        ),
        config_file,
    )

    endpoint = config.benchmark.endpoint
    assert endpoint.template is not None
    assert endpoint.template.body == '{"prompt": {{ text|tojson }}}'
    assert endpoint.template.response_field == "output.text"
    assert endpoint.extra == {"temperature": 0.2}


def test_template_endpoint_cli_overrides_existing_yaml_template_fields(
    config_file: Path,
) -> None:
    content = _BASE_YAML.replace(
        "    urls: [http://localhost:8000]",
        "    urls: [http://localhost:8000]\n    type: template\n"
        "    template: {body: '{\"old\": 1}', responseField: predictions.0.text}",
    )
    config_file.write_text(content, encoding="utf-8")

    body_only = resolve_config(
        CLIConfig(extra_inputs=['payload_template:{"new": 2}']),
        config_file,
    )
    assert body_only.benchmark.endpoint.template is not None
    assert body_only.benchmark.endpoint.template.body == '{"new": 2}'
    assert body_only.benchmark.endpoint.template.response_field == "predictions.0.text"
    assert body_only.benchmark.endpoint.extra == {"temperature": 0.2}

    field_only = resolve_config(
        CLIConfig(extra_inputs=["response_field:data.answer"]),
        config_file,
    )
    assert field_only.benchmark.endpoint.template is not None
    assert field_only.benchmark.endpoint.template.body == '{"old": 1}'
    assert field_only.benchmark.endpoint.template.response_field == "data.answer"
    assert field_only.benchmark.endpoint.extra == {"temperature": 0.2}


def test_raw_endpoint_cli_extra_inputs_stays_in_extra(config_file: Path) -> None:
    config = resolve_config(
        CLIConfig(
            endpoint_type="raw",
            extra_inputs=["payload_template:example", "response_field:result.text"],
        ),
        config_file,
    )

    assert config.benchmark.endpoint.template is None
    assert config.benchmark.endpoint.extra == {
        "temperature": 0.2,
        "payload_template": "example",
        "response_field": "result.text",
    }


def test_template_endpoint_body_only_override_preserves_inherited_or_explicit_selector(
    config_file: Path,
) -> None:
    yaml_from_extra = _BASE_YAML.replace(
        "    urls: [http://localhost:8000]",
        "    urls: [http://localhost:8000]\n    type: template",
    ).replace(
        "    extra: {temperature: 0.2}",
        "    extra: {temperature: 0.2, payload_template: '{\"old\": 1}', "
        "response_field: predictions.0.text}",
    )
    config_file.write_text(yaml_from_extra, encoding="utf-8")

    inherited = resolve_config(
        CLIConfig(extra_inputs=['payload_template:{"new": 2}']),
        config_file,
    )
    assert inherited.benchmark.endpoint.template is not None
    assert inherited.benchmark.endpoint.template.body == '{"new": 2}'
    assert inherited.benchmark.endpoint.template.response_field == "predictions.0.text"
    assert inherited.benchmark.endpoint.extra == {"temperature": 0.2}

    yaml_with_explicit_template = _BASE_YAML.replace(
        "    urls: [http://localhost:8000]",
        "    urls: [http://localhost:8000]\n    type: template\n"
        "    template: {body: '{\"old\": 1}', responseField: explicit.selector}",
    ).replace(
        "    extra: {temperature: 0.2}",
        "    extra: {temperature: 0.2, response_field: ignored.extra.selector}",
    )
    config_file.write_text(yaml_with_explicit_template, encoding="utf-8")

    explicit = resolve_config(
        CLIConfig(extra_inputs=['payload_template:{"new": 2}']),
        config_file,
    )
    assert explicit.benchmark.endpoint.template is not None
    assert explicit.benchmark.endpoint.template.body == '{"new": 2}'
    assert explicit.benchmark.endpoint.template.response_field == "explicit.selector"


def test_jinja_typed_endpoint_sweep_applies_cli_response_field_per_variation(
    tmp_path: Path,
) -> None:
    sweep_yaml = tmp_path / "sweep.yaml"
    sweep_yaml.write_text(
        textwrap.dedent("""\
        variables:
          endpoint_kind: raw
        sweep:
          type: grid
          parameters:
            variables.endpoint_kind: [raw, template]
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            urls: [http://localhost:8000]
            type: "{{ endpoint_kind }}"
            template:
              body: '{"prompt": {{ text|tojson }}}'
              responseField: old.selector
            extra: {temperature: 0.2}
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        """),
        encoding="utf-8",
    )

    config = resolve_config(
        CLIConfig(extra_inputs=["response_field:new.selector"]),
        sweep_yaml,
    )
    plan = build_benchmark_plan(config)

    by_type = {cfg.endpoint.type: cfg.endpoint for cfg in plan.configs}
    assert by_type[EndpointType.RAW].extra == {
        "temperature": 0.2,
        "response_field": "new.selector",
    }
    assert by_type[EndpointType.TEMPLATE].template is not None
    assert by_type[EndpointType.TEMPLATE].template.response_field == "new.selector"
    assert by_type[EndpointType.TEMPLATE].extra == {"temperature": 0.2}


def test_scenario_and_variant_sweeps_preserve_cli_response_field_on_raw_runs(
    tmp_path: Path,
) -> None:
    scenario_yaml = tmp_path / "scenarios.yaml"
    scenario_yaml.write_text(
        textwrap.dedent("""\
        sweep:
          type: scenarios
          runs:
            - name: raw_run
              benchmark:
                endpoint:
                  type: raw
            - name: tpl_run
              benchmark:
                phases:
                  - name: measured
                    concurrency: 4
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            urls: [http://localhost:8000]
            type: template
            template:
              body: '{"prompt": {{ text|tojson }}}'
              responseField: old.selector
            extra: {temperature: 0.2}
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        """),
        encoding="utf-8",
    )

    base_yaml = tmp_path / "base_template.yaml"
    base_yaml.write_text(
        textwrap.dedent("""\
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            urls: [http://localhost:8000]
            type: template
            template:
              body: '{"prompt": {{ text|tojson }}}'
              responseField: old.selector
            extra: {temperature: 0.2}
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        """),
        encoding="utf-8",
    )

    scenario_cfg = resolve_config(
        CLIConfig(extra_inputs=["response_field:cli.selector"]),
        scenario_yaml,
    )
    variant_cfg = resolve_config(
        CLIConfig(
            extra_inputs=["response_field:cli.selector"],
            sweep_variants=["raw_run: endpoint-type=raw", "tpl_run: concurrency=4"],
        ),
        base_yaml,
    )

    for cfg in (
        scenario_cfg,
        variant_cfg,
        AIPerfConfig.model_validate(
            scenario_cfg.model_dump(
                mode="json", by_alias=True, exclude_unset=True, exclude_none=True
            )
        ),
        AIPerfConfig.model_validate(
            variant_cfg.model_dump(
                mode="json", by_alias=True, exclude_unset=True, exclude_none=True
            )
        ),
    ):
        plan = build_benchmark_plan(cfg)
        by_type = {item.endpoint.type: item.endpoint for item in plan.configs}
        assert by_type[EndpointType.RAW].extra == {
            "temperature": 0.2,
            "response_field": "cli.selector",
        }
        assert by_type[EndpointType.TEMPLATE].template is not None
        assert by_type[EndpointType.TEMPLATE].template.response_field == "cli.selector"
        assert by_type[EndpointType.TEMPLATE].extra == {"temperature": 0.2}


def test_variant_response_field_overrides_outer_cli_response_field(
    tmp_path: Path,
) -> None:
    base_yaml = tmp_path / "base_template.yaml"
    base_yaml.write_text(
        textwrap.dedent("""\
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            urls: [http://localhost:8000]
            type: template
            template:
              body: '{"prompt": {{ text|tojson }}}'
              responseField: old.selector
            extra: {temperature: 0.2}
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        """),
        encoding="utf-8",
    )

    jinja_yaml = tmp_path / "jinja_template.yaml"
    jinja_yaml.write_text(
        textwrap.dedent("""\
        variables:
          endpoint_kind: template
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            urls: [http://localhost:8000]
            type: "{{ endpoint_kind }}"
            template:
              body: '{"prompt": {{ text|tojson }}}'
              responseField: old.selector
            extra: {temperature: 0.2}
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        """),
        encoding="utf-8",
    )

    cli = CLIConfig(
        extra_inputs=["response_field:outer.selector"],
        sweep_variants=[
            "custom_sel: extra-inputs=response_field:variant.selector",
            "inherit_sel: concurrency=4",
        ],
    )

    for yaml_path in (base_yaml, jinja_yaml):
        resolved = resolve_config(cli, yaml_path)
        for cfg in (
            resolved,
            AIPerfConfig.model_validate(
                resolved.model_dump(
                    mode="json", by_alias=True, exclude_unset=True, exclude_none=True
                )
            ),
        ):
            plan = build_benchmark_plan(cfg)
            by_label = {
                var.label: item.endpoint
                for item, var in zip(plan.configs, plan.variations, strict=True)
            }
            assert by_label["custom_sel"].template is not None
            assert by_label["custom_sel"].template.response_field == "variant.selector"
            assert by_label["custom_sel"].extra == {"temperature": 0.2}
            assert by_label["inherit_sel"].template is not None
            assert by_label["inherit_sel"].template.response_field == "outer.selector"
            assert by_label["inherit_sel"].extra == {"temperature": 0.2}


def test_serialized_grid_and_zip_sweeps_over_endpoint_type_preserve_cli_response_field(
    tmp_path: Path,
) -> None:
    grid_yaml = tmp_path / "grid_endpoint_type.yaml"
    grid_yaml.write_text(
        textwrap.dedent("""\
        sweep:
          type: grid
          parameters:
            endpoint.type: [template, raw]
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            urls: [http://localhost:8000]
            type: template
            template:
              body: '{"prompt": {{ text|tojson }}}'
              responseField: old.selector
            extra: {temperature: 0.2}
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        """),
        encoding="utf-8",
    )

    zip_yaml = tmp_path / "zip_endpoint_type.yaml"
    zip_yaml.write_text(
        textwrap.dedent("""\
        sweep:
          type: zip
          parameters:
            endpoint.type: [raw, template]
            phases.measured.concurrency: [2, 4]
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            urls: [http://localhost:8000]
            type: raw
            template:
              body: '{"prompt": {{ text|tojson }}}'
              responseField: old.selector
            extra: {temperature: 0.2}
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        """),
        encoding="utf-8",
    )

    for yaml_path in (grid_yaml, zip_yaml):
        resolved = resolve_config(
            CLIConfig(extra_inputs=["response_field:new.selector"]),
            yaml_path,
        )
        restored = AIPerfConfig.model_validate(
            resolved.model_dump(
                mode="json", by_alias=True, exclude_unset=True, exclude_none=True
            )
        )
        for cfg in (resolved, restored):
            plan = build_benchmark_plan(cfg)
            by_type = {item.endpoint.type: item.endpoint for item in plan.configs}
            assert by_type[EndpointType.RAW].extra == {
                "temperature": 0.2,
                "response_field": "new.selector",
            }
            assert by_type[EndpointType.TEMPLATE].template is not None
            assert (
                by_type[EndpointType.TEMPLATE].template.response_field == "new.selector"
            )
            assert by_type[EndpointType.TEMPLATE].extra == {"temperature": 0.2}


def test_scenario_jinja_response_field_retains_rendered_value_under_outer_cli_extra_inputs(
    tmp_path: Path,
) -> None:
    scenario_yaml = tmp_path / "scenario_jinja_selector.yaml"
    scenario_yaml.write_text(
        textwrap.dedent("""\
        variables:
          endpoint_kind: template
          selector: default.selector
        sweep:
          type: scenarios
          runs:
            - name: jinja_tpl_run
              variables:
                selector: rendered.scenario.selector
              benchmark:
                endpoint:
                  extra:
                    response_field: "{{ selector }}"
            - name: inherit_cli_run
              benchmark:
                phases:
                  - name: measured
                    concurrency: 4
            - name: raw_run
              variables:
                endpoint_kind: raw
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            urls: [http://localhost:8000]
            type: "{{ endpoint_kind }}"
            template:
              body: '{"prompt": {{ text|tojson }}}'
              responseField: old.selector
            extra: {temperature: 0.2}
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        """),
        encoding="utf-8",
    )

    resolved = resolve_config(
        CLIConfig(extra_inputs=["response_field:outer.selector"]),
        scenario_yaml,
    )
    plan = build_benchmark_plan(resolved)
    by_label = {
        var.label: item.endpoint
        for item, var in zip(plan.configs, plan.variations, strict=True)
    }

    assert by_label["jinja_tpl_run"].type == EndpointType.TEMPLATE
    assert by_label["jinja_tpl_run"].template is not None
    assert (
        by_label["jinja_tpl_run"].template.response_field
        == "rendered.scenario.selector"
    )
    assert by_label["jinja_tpl_run"].extra == {"temperature": 0.2}

    assert by_label["inherit_cli_run"].type == EndpointType.TEMPLATE
    assert by_label["inherit_cli_run"].template is not None
    assert by_label["inherit_cli_run"].template.response_field == "outer.selector"
    assert by_label["inherit_cli_run"].extra == {"temperature": 0.2}

    assert by_label["raw_run"].type == EndpointType.RAW
    assert by_label["raw_run"].extra == {
        "temperature": 0.2,
        "response_field": "outer.selector",
    }


def test_scenario_extra_overrides_apply_when_endpoint_type_does_not_vary(
    tmp_path: Path,
) -> None:
    scenario_yaml = tmp_path / "scenario_fixed_template_type.yaml"
    scenario_yaml.write_text(
        textwrap.dedent("""\
        sweep:
          type: scenarios
          runs:
            - name: custom_scenario
              benchmark:
                endpoint:
                  extra:
                    payload_template: '{"scenario_prompt": {{ text|tojson }}}'
                    response_field: scenario.selector
            - name: inherit_scenario
              benchmark:
                phases:
                  - name: measured
                    concurrency: 4
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            urls: [http://localhost:8000]
            type: template
            template:
              body: '{"base_prompt": {{ text|tojson }}}'
              responseField: base.selector
            extra: {temperature: 0.2}
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        """),
        encoding="utf-8",
    )

    resolved = resolve_config(
        CLIConfig(
            extra_inputs=[
                'payload_template:{"cli_prompt": {{ text|tojson }}}',
                "response_field:cli.selector",
            ]
        ),
        scenario_yaml,
    )
    restored = AIPerfConfig.model_validate(
        resolved.model_dump(
            mode="json", by_alias=True, exclude_unset=True, exclude_none=True
        )
    )

    for cfg in (resolved, restored):
        plan = build_benchmark_plan(cfg)
        by_label = {
            var.label: item.endpoint
            for item, var in zip(plan.configs, plan.variations, strict=True)
        }
        assert by_label["custom_scenario"].template is not None
        assert (
            by_label["custom_scenario"].template.body
            == '{"scenario_prompt": {{ text|tojson }}}'
        )
        assert (
            by_label["custom_scenario"].template.response_field == "scenario.selector"
        )
        assert by_label["custom_scenario"].extra == {"temperature": 0.2}

        assert by_label["inherit_scenario"].template is not None
        assert (
            by_label["inherit_scenario"].template.body
            == '{"cli_prompt": {{ text|tojson }}}'
        )
        assert by_label["inherit_scenario"].template.response_field == "cli.selector"
        assert by_label["inherit_scenario"].extra == {"temperature": 0.2}


def test_jinja_endpoint_type_without_sweep_does_not_leak_carried_response_field(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "jinja_no_sweep.yaml"
    config_path.write_text(
        textwrap.dedent("""\
        variables:
          endpoint_kind: template
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            type: "{{ endpoint_kind }}"
            urls: [http://localhost:8000]
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        """),
        encoding="utf-8",
    )
    resolved = resolve_config(
        CLIConfig(
            extra_inputs=[
                'payload_template:{"prompt": {{ text|tojson }}}',
                "response_field:data.reply",
            ]
        ),
        config_path,
    )
    assert resolved.benchmark.endpoint.template is not None
    assert resolved.benchmark.endpoint.template.response_field == "data.reply"
    assert resolved.benchmark.endpoint.extra == {}

    plan = build_benchmark_plan(resolved)
    assert len(plan.configs) == 1
    assert plan.configs[0].endpoint.template is not None
    assert plan.configs[0].endpoint.template.response_field == "data.reply"
    assert plan.configs[0].endpoint.extra == {}

    restored = AIPerfConfig.model_validate(
        resolved.model_dump(
            mode="json", by_alias=True, exclude_unset=True, exclude_none=True
        )
    )
    assert restored.benchmark.endpoint.extra == {}


def test_raw_sweep_variations_keep_yaml_authored_extra_response_field_under_body_only_cli_override(
    tmp_path: Path,
) -> None:
    for idx, sweep_block in enumerate(
        (
            """\
sweep:
  type: grid
  parameters:
    endpoint.type: [template, raw]
""",
            """\
sweep:
  type: scenarios
  runs:
    - name: tpl_run
    - name: raw_run
      benchmark:
        endpoint:
          type: raw
""",
        )
    ):
        config_path = tmp_path / f"yaml_extra_rf_sweep_{idx}.yaml"
        base_yaml = textwrap.dedent("""\
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            type: template
            urls: [http://localhost:8000]
            extra:
              payload_template: '{"prompt": "old"}'
              response_field: result.text
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        """)
        config_path.write_text(base_yaml + "\n" + sweep_block, encoding="utf-8")
        resolved = resolve_config(
            CLIConfig(extra_inputs=['payload_template:{"prompt": {{ text|tojson }}}']),
            config_path,
        )
        restored = AIPerfConfig.model_validate(
            resolved.model_dump(
                mode="json", by_alias=True, exclude_unset=True, exclude_none=True
            )
        )
        for candidate in (resolved, restored):
            plan = build_benchmark_plan(candidate)
            assert len(plan.configs) == 2
            tpl_ep, raw_ep = plan.configs[0].endpoint, plan.configs[1].endpoint
            assert tpl_ep.template is not None
            assert tpl_ep.template.body == '{"prompt": {{ text|tojson }}}'
            assert tpl_ep.template.response_field == "result.text"
            assert "response_field" not in tpl_ep.extra
            assert raw_ep.extra.get("response_field") == "result.text"


def test_whole_map_endpoint_extra_sweep_axis_overrides_outer_cli_response_field(
    tmp_path: Path,
) -> None:
    for idx, ep_type_header in enumerate(
        (
            "type: template",
            'type: "{{ endpoint_kind }}"',
        )
    ):
        config_path = tmp_path / f"whole_extra_axis_{idx}.yaml"
        yaml_text = textwrap.dedent("""\
        variables:
          endpoint_kind: template
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            __EP_TYPE__
            urls: [http://localhost:8000]
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        sweep:
          type: grid
          parameters:
            endpoint.extra:
              - response_field: swept.first
                temperature: 0.1
              - response_field: swept.second
                temperature: 0.9
        """).replace("__EP_TYPE__", ep_type_header)
        config_path.write_text(yaml_text, encoding="utf-8")
        resolved = resolve_config(
            CLIConfig(
                extra_inputs=[
                    'payload_template:{"prompt": {{ text|tojson }}}',
                    "response_field:outer.cli",
                ]
            ),
            config_path,
        )
        plan = build_benchmark_plan(resolved)
        assert len(plan.configs) == 2
        assert plan.configs[0].endpoint.template is not None
        assert plan.configs[0].endpoint.template.body == '{"prompt": {{ text|tojson }}}'
        assert plan.configs[0].endpoint.template.response_field == "swept.first"
        assert plan.configs[0].endpoint.extra == {"temperature": 0.1}
        assert plan.configs[1].endpoint.template is not None
        assert plan.configs[1].endpoint.template.body == '{"prompt": {{ text|tojson }}}'
        assert plan.configs[1].endpoint.template.response_field == "swept.second"
        assert plan.configs[1].endpoint.extra == {"temperature": 0.9}


@pytest.mark.parametrize("sweep_type", ["grid", "zip"])
def test_grid_and_zip_sweeps_preserve_swept_template_response_field_across_case_spellings(
    tmp_path: Path, sweep_type: str
) -> None:
    snake_over_camel = tmp_path / f"{sweep_type}_snake.yaml"
    snake_over_camel.write_text(
        textwrap.dedent(f"""\
        sweep:
          type: {sweep_type}
          parameters:
            endpoint.template.response_field: [first.selector, second.selector]
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            urls: [http://localhost:8000]
            type: template
            template:
              body: '{{"prompt": {{{{ text|tojson }}}}}}'
              responseField: base.selector
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        """),
        encoding="utf-8",
    )
    resolved_snake = resolve_config(CLIConfig(), snake_over_camel)
    restored_snake = AIPerfConfig.model_validate(
        resolved_snake.model_dump(
            mode="json", by_alias=True, exclude_unset=True, exclude_none=True
        )
    )
    for cfg in (resolved_snake, restored_snake):
        plan = build_benchmark_plan(cfg)
        assert [
            c.endpoint.template.response_field
            for c in plan.configs
            if c.endpoint.template is not None
        ] == ["first.selector", "second.selector"]

    camel_over_snake = tmp_path / f"{sweep_type}_camel.yaml"
    camel_over_snake.write_text(
        textwrap.dedent(f"""\
        sweep:
          type: {sweep_type}
          parameters:
            endpoint.template.responseField: [alpha.selector, beta.selector]
        benchmark:
          models:
            items:
              - name: yaml-model
          endpoint:
            urls: [http://localhost:8000]
            type: template
            template:
              body: '{{"prompt": {{{{ text|tojson }}}}}}'
              response_field: base.selector
          datasets:
            - name: workload
              type: synthetic
          phases:
            - name: measured
              kind: profiling
              type: concurrency
              concurrency: 2
              requests: 4
        """),
        encoding="utf-8",
    )
    resolved_camel = resolve_config(CLIConfig(), camel_over_snake)
    restored_camel = AIPerfConfig.model_validate(
        resolved_camel.model_dump(
            mode="json", by_alias=True, exclude_unset=True, exclude_none=True
        )
    )
    for cfg_camel in (resolved_camel, restored_camel):
        plan_camel = build_benchmark_plan(cfg_camel)
        assert [
            c.endpoint.template.response_field
            for c in plan_camel.configs
            if c.endpoint.template is not None
        ] == ["alpha.selector", "beta.selector"]


def test_cli_only_non_template_endpoint_preserves_extra_inputs_while_template_and_omitted_promote() -> (
    None
):
    raw_cfg = convert_cli_to_aiperf(
        CLIConfig(
            model_names=["cli-model"],
            endpoint_type=EndpointType.RAW,
            extra_inputs=[
                'payload_template:{"prompt": "raw"}',
                "response_field:raw.selector",
                "temperature:0.4",
            ],
        )
    )
    assert raw_cfg.benchmark.endpoint.type == EndpointType.RAW
    assert raw_cfg.benchmark.endpoint.template is None
    assert raw_cfg.benchmark.endpoint.extra == {
        "payload_template": '{"prompt": "raw"}',
        "response_field": "raw.selector",
        "temperature": 0.4,
    }

    omitted_cfg = convert_cli_to_aiperf(
        CLIConfig(
            model_names=["cli-model"],
            extra_inputs=[
                'payload_template:{"prompt": {{ text|tojson }}}',
                "response_field:inferred.selector",
            ],
        )
    )
    assert omitted_cfg.benchmark.endpoint.type == EndpointType.TEMPLATE
    assert omitted_cfg.benchmark.endpoint.template is not None
    assert omitted_cfg.benchmark.endpoint.template.response_field == "inferred.selector"
    assert omitted_cfg.benchmark.endpoint.extra == {}

    explicit_tpl_cfg = convert_cli_to_aiperf(
        CLIConfig(
            model_names=["cli-model"],
            endpoint_type=EndpointType.TEMPLATE,
            extra_inputs=[
                'payload_template:{"prompt": {{ text|tojson }}}',
                "response_field:explicit.selector",
            ],
        )
    )
    assert explicit_tpl_cfg.benchmark.endpoint.type == EndpointType.TEMPLATE
    assert explicit_tpl_cfg.benchmark.endpoint.template is not None
    assert (
        explicit_tpl_cfg.benchmark.endpoint.template.response_field
        == "explicit.selector"
    )
    assert explicit_tpl_cfg.benchmark.endpoint.extra == {}
