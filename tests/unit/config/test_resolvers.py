# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for config resolver chain and individual resolvers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import orjson
import pytest
from pydantic import ValidationError
from pytest import param

from aiperf.config import BenchmarkConfig
from aiperf.config.gpu_telemetry import GpuTelemetryConfig
from aiperf.config.phases import ConcurrencyPhase
from aiperf.config.resolution.plan import BenchmarkRun, ResolvedConfig
from aiperf.config.resolution.resolvers import (
    ArtifactDirResolver,
    CommConfigResolver,
    ConfigResolver,
    ConfigResolverChain,
    DatasetResolver,
    GpuMetricsResolver,
    ScenarioResolver,
    TimingResolver,
    TokenizerResolver,
    _describe_phase,
    _describe_rate_phase,
    build_default_resolver_chain,
)
from aiperf.config.tokenizer import TokenizerConfig
from aiperf.plugin.enums import CustomDatasetType, PhaseType

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_run(config: object, *, artifact_dir: Path | None = None) -> BenchmarkRun:
    """Build a minimal BenchmarkRun wrapping a config."""
    return BenchmarkRun(
        benchmark_id="test-run",
        cfg=config,
        artifact_dir=artifact_dir or Path("/tmp/test-artifacts"),
    )


@pytest.fixture()
def minimal_config():
    """Minimal BenchmarkConfig with synthetic dataset and concurrency phase."""
    from aiperf.config import BenchmarkConfig

    return BenchmarkConfig(
        models=["test-model"],
        endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
        datasets=[
            {
                "name": "profiling",
                "type": "synthetic",
                "entries": 10,
                "prompts": {"isl": 32},
            }
        ],
        phases=[
            {
                "name": "profiling",
                "type": "concurrency",
                "duration": 60,
                "concurrency": 1,
            }
        ],
    )


@pytest.fixture()
def run_with_config(minimal_config, tmp_path):
    return _make_run(minimal_config, artifact_dir=tmp_path / "artifacts")


# ---------------------------------------------------------------------------
# Resolved runtime state
# ---------------------------------------------------------------------------


def test_resolved_config_rejects_negative_dataset_root_count() -> None:
    with pytest.raises(ValidationError, match="dataset_root_count"):
        ResolvedConfig(dataset_root_count={"profiling": -1})


# ---------------------------------------------------------------------------
# Protocol compliance
# ---------------------------------------------------------------------------


class TestConfigResolverProtocol:
    def test_all_resolvers_satisfy_protocol(self):
        resolvers = [
            ArtifactDirResolver(),
            TokenizerResolver(),
            GpuMetricsResolver(),
            DatasetResolver(),
            TimingResolver(),
        ]
        for r in resolvers:
            assert isinstance(r, ConfigResolver)

    def test_custom_resolver_satisfies_protocol(self):
        class MyResolver:
            def resolve(self, run: BenchmarkRun) -> None:
                pass

        assert isinstance(MyResolver(), ConfigResolver)


# ---------------------------------------------------------------------------
# ConfigResolverChain
# ---------------------------------------------------------------------------


class TestConfigResolverChain:
    def test_resolve_all_calls_resolvers_in_order(self, run_with_config):
        call_order: list[str] = []

        class RecordingResolver:
            def __init__(self, name: str) -> None:
                self._name = name

            def resolve(self, run: BenchmarkRun) -> None:
                call_order.append(self._name)

        chain = ConfigResolverChain(
            [
                RecordingResolver("first"),
                RecordingResolver("second"),
                RecordingResolver("third"),
            ]
        )
        chain.resolve_all(run_with_config)
        assert call_order == ["first", "second", "third"]

    def test_empty_chain_is_noop(self, run_with_config):
        chain = ConfigResolverChain([])
        chain.resolve_all(run_with_config)

    def test_resolver_exception_propagates(self, run_with_config):
        class FailingResolver:
            def resolve(self, run: BenchmarkRun) -> None:
                raise ValueError("boom")

        chain = ConfigResolverChain([FailingResolver()])
        with pytest.raises(ValueError, match="boom"):
            chain.resolve_all(run_with_config)


# ---------------------------------------------------------------------------
# ArtifactDirResolver
# ---------------------------------------------------------------------------


class TestArtifactDirResolver:
    def test_creates_directory(self, minimal_config, tmp_path):
        target = tmp_path / "nested" / "artifacts"
        run = _make_run(minimal_config, artifact_dir=target)

        ArtifactDirResolver().resolve(run)

        assert target.exists()
        assert target.is_dir()
        assert run.resolved.artifact_dir_created is True

    def test_resolves_to_absolute_path(self, minimal_config, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        run = _make_run(minimal_config, artifact_dir=Path("relative/dir"))

        ArtifactDirResolver().resolve(run)

        assert run.artifact_dir.is_absolute()
        assert run.resolved.artifact_dir_created is True

    def test_idempotent_on_existing_dir(self, minimal_config, tmp_path):
        target = tmp_path / "artifacts"
        target.mkdir()
        run = _make_run(minimal_config, artifact_dir=target)

        ArtifactDirResolver().resolve(run)

        assert run.resolved.artifact_dir_created is True

    def test_resolve_for_probe_skips_user_files_materialization(self, tmp_path):
        """Probe runs must NOT materialize user_files (they re-run per variation).

        ``cli_runner._estimate_and_log_duration`` clones the user's first config
        into a probe run only to estimate duration. After Task 6 the resolver
        also wrote user_files; that produced a stray artifact tree before the
        actual benchmark and could bake in template values (e.g. ``epoch``)
        that don't match the per-variation runs.
        """
        from aiperf.config.loader import load_config_from_string

        yaml_str = """
            benchmark:
              artifacts:
                user_files:
                  - path: input_config.json
                    format: json
                    content:
                      note: "literal value"
              models:
                - test/model
              endpoint:
                type: chat
                urls: ["http://localhost:8000"]
              datasets:
                - name: default
                  type: synthetic
                  entries: 10
                  prompts:
                    isl: 32
                    osl: 16
              phases:
                - name: profiling
                  type: concurrency
                  requests: 10
                  concurrency: 1
        """
        # Probe run: target dir gets created, but user_files MUST NOT exist.
        probe_dir = tmp_path / "probe"
        probe_cfg = load_config_from_string(yaml_str)
        probe_cfg.benchmark.artifacts.dir = probe_dir
        probe_run = _make_run(probe_cfg.benchmark, artifact_dir=probe_dir)
        ArtifactDirResolver().resolve(probe_run, for_probe=True)
        assert probe_dir.is_dir()
        assert not (probe_dir / "input_config.json").exists()

        # Real per-variation run (default for_probe=False) DOES materialize.
        real_dir = tmp_path / "real"
        real_cfg = load_config_from_string(yaml_str)
        real_cfg.benchmark.artifacts.dir = real_dir
        real_run = _make_run(real_cfg.benchmark, artifact_dir=real_dir)
        ArtifactDirResolver().resolve(real_run)
        assert (real_dir / "input_config.json").exists()

    @pytest.mark.parametrize(
        "supply_run_meta,expected_job_name,expected_epoch",
        [
            param(False, "real", None, id="local_derives_meta_from_artifact_dir"),
            param(True, "bench-job", "1714069323", id="supplied_meta_wins"),
        ],
    )  # fmt: skip
    def test_resolve_user_files_context_prefers_supplied_run_meta(
        self, tmp_path, supply_run_meta, expected_job_name, expected_epoch
    ):
        """``BenchmarkRun.run_meta`` overrides path-derived identity when set.

        The Kubernetes launcher freezes a RunMeta into the serialized run
        because every pod's artifact dir is the fixed ``/results`` mount. Local
        runs leave it None and must keep deriving from the resolved dir.
        """
        from aiperf.config.loader import load_config_from_string
        from aiperf.config.user_files import RunMeta

        yaml_str = """
            benchmark:
              artifacts:
                user_files:
                  - path: notes.md
                    format: text
                    content: "{{ job_name }}|{{ epoch }}"
              models:
                - test/model
              endpoint:
                type: chat
                urls: ["http://localhost:8000"]
              datasets:
                - name: default
                  type: synthetic
                  entries: 10
                  prompts:
                    isl: 32
                    osl: 16
              phases:
                - name: profiling
                  type: concurrency
                  requests: 10
                  concurrency: 1
        """
        run_dir = tmp_path / "real"
        cfg = load_config_from_string(yaml_str)
        cfg.benchmark.artifacts.dir = run_dir
        run = _make_run(cfg.benchmark, artifact_dir=run_dir)
        if supply_run_meta:
            run.run_meta = RunMeta(
                epoch="1714069323", job_name="bench-job", namespace="bench-ns"
            )

        ArtifactDirResolver().resolve(run)

        job_name, epoch = (run_dir / "notes.md").read_text().split("|")
        assert job_name == expected_job_name
        if expected_epoch is None:
            assert epoch.isdigit()
        else:
            assert epoch == expected_epoch

    def test_user_centric_default_artifact_name_uses_current_fields(self, tmp_path):
        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[
                {
                    "name": "main",
                    "type": "synthetic",
                    "entries": 10,
                    "turns": {"mean": 2},
                    "prompts": {"isl": 32, "osl": 16},
                }
            ],
            phases=[
                {
                    "name": "profiling",
                    "type": "user_centric",
                    "requests": 2,
                    "users": 2,
                    "rate": 1.0,
                }
            ],
        )
        run = _make_run(config, artifact_dir=tmp_path / "artifacts")

        ArtifactDirResolver().resolve(run)

        assert "user_centric-users2-qps1.0" in run.artifact_dir.name

    def test_resolve_purges_stale_output_fragments(self, minimal_config, tmp_path):
        """Stale fragment files from a prior failed run are removed at resolve time."""
        target = tmp_path / "artifacts"
        target.mkdir()
        fragments_dir = target / "output_fragments"
        fragments_dir.mkdir()
        stale = fragments_dir / "output_fragments_old_service_id.jsonl"
        stale.write_text('{"session_num": 999}\n')

        minimal_config.artifacts.export_outputs_json = True
        minimal_config.artifacts.dir = target
        run = _make_run(minimal_config, artifact_dir=target)

        ArtifactDirResolver().resolve(run)

        assert not stale.exists()

    def test_resolve_skips_fragment_purge_when_export_disabled(
        self, minimal_config, tmp_path
    ):
        """Fragment directory is left alone when export_outputs_json is False."""
        target = tmp_path / "artifacts"
        target.mkdir()
        fragments_dir = target / "output_fragments"
        fragments_dir.mkdir()
        stale = fragments_dir / "output_fragments_old_service_id.jsonl"
        stale.write_text('{"session_num": 999}\n')

        minimal_config.artifacts.export_outputs_json = False
        minimal_config.artifacts.dir = target
        run = _make_run(minimal_config, artifact_dir=target)

        ArtifactDirResolver().resolve(run)

        assert stale.exists()


# ---------------------------------------------------------------------------
# TokenizerResolver
# ---------------------------------------------------------------------------


class TestTokenizerResolver:
    def test_runs_validator_even_when_tokenizer_unset(self, run_with_config):
        """Resolver always invokes the validator so fake-model detection fires
        even when the user passed no `--tokenizer*` flags (and v1 left
        ``cfg.benchmark.tokenizer`` as None).
        """
        run_with_config.cfg = run_with_config.cfg.model_copy(update={"tokenizer": None})

        with patch(
            "aiperf.common.tokenizer_validator.validate_tokenizer_early",
            return_value=None,
        ) as mock_validate:
            TokenizerResolver().resolve(run_with_config)

        mock_validate.assert_called_once()
        assert run_with_config.resolved.tokenizer_names is None

    def test_calls_validator_when_tokenizer_set(self, minimal_config, tmp_path):
        config = minimal_config.model_copy(
            update={"tokenizer": TokenizerConfig(name="test-tok")}
        )
        run = _make_run(config, artifact_dir=tmp_path)

        with patch(
            "aiperf.common.tokenizer_validator.validate_tokenizer_early",
            return_value={"test-model": "resolved-tok"},
        ) as mock_validate:
            TokenizerResolver().resolve(run)

        assert run.resolved.tokenizer_names == {"test-model": "resolved-tok"}
        mock_validate.assert_called_once()


# ---------------------------------------------------------------------------
# GpuMetricsResolver
# ---------------------------------------------------------------------------


class TestGpuMetricsResolver:
    def test_skips_when_no_metrics_file(self, run_with_config):
        GpuMetricsResolver().resolve(run_with_config)
        assert run_with_config.resolved.gpu_custom_metrics is None

    def test_validates_csv_when_configured(self, minimal_config, tmp_path):
        csv_file = tmp_path / "metrics.csv"
        csv_file.write_text("# header\n")

        config = minimal_config.model_copy(
            update={"gpu_telemetry": GpuTelemetryConfig(metrics_file=csv_file)}
        )
        run = _make_run(config, artifact_dir=tmp_path)

        mock_instance = MagicMock()
        mock_instance.build_custom_metrics_from_csv.return_value = (
            [("GPU Power", "gpu_power", "W")],
            {"DCGM_FI_DEV_POWER": "gpu_power"},
        )
        with patch(
            "aiperf.gpu_telemetry.metrics_config.MetricsConfigLoader",
            return_value=mock_instance,
        ):
            GpuMetricsResolver().resolve(run)

        assert run.resolved.gpu_custom_metrics == [("GPU Power", "gpu_power", "W")]
        assert run.resolved.gpu_dcgm_mappings == {"DCGM_FI_DEV_POWER": "gpu_power"}
        mock_instance.build_custom_metrics_from_csv.assert_called_once_with(csv_file)

    def test_propagates_error(self, minimal_config, tmp_path):
        csv_file = tmp_path / "bad.csv"
        csv_file.write_text("")

        config = minimal_config.model_copy(
            update={"gpu_telemetry": GpuTelemetryConfig(metrics_file=csv_file)}
        )
        run = _make_run(config, artifact_dir=tmp_path)

        mock_instance = MagicMock()
        mock_instance.build_custom_metrics_from_csv.side_effect = ValueError("bad csv")
        with (
            patch(
                "aiperf.gpu_telemetry.metrics_config.MetricsConfigLoader",
                return_value=mock_instance,
            ),
            pytest.raises(ValueError, match="bad csv"),
        ):
            GpuMetricsResolver().resolve(run)


# ---------------------------------------------------------------------------
# DatasetResolver
# ---------------------------------------------------------------------------


class TestDatasetResolver:
    def test_skips_synthetic_datasets(self, run_with_config):
        DatasetResolver().resolve(run_with_config)
        assert run_with_config.resolved.dataset_file_paths is None

    def test_resolves_file_dataset_paths(self, tmp_path):
        dataset_file = tmp_path / "data.jsonl"
        dataset_file.write_text('{"prompt": "hello"}\n')

        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[{"name": "profiling", "type": "file", "path": str(dataset_file)}],
            phases=[
                {
                    "name": "profiling",
                    "type": "concurrency",
                    "requests": 10,
                    "concurrency": 1,
                }
            ],
        )
        run = _make_run(config, artifact_dir=tmp_path / "out")

        DatasetResolver().resolve(run)

        assert run.resolved.dataset_file_paths is not None
        assert "profiling" in run.resolved.dataset_file_paths
        assert run.resolved.dataset_file_paths["profiling"].is_absolute()

    def test_raises_on_missing_file(self, tmp_path):
        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[
                {"name": "main", "type": "file", "path": "/nonexistent/data.jsonl"}
            ],
            phases=[
                {
                    "name": "profiling",
                    "type": "concurrency",
                    "requests": 10,
                    "concurrency": 1,
                }
            ],
        )
        run = _make_run(config, artifact_dir=tmp_path / "out")

        with pytest.raises(FileNotFoundError, match="Dataset 'main' file not found"):
            DatasetResolver().resolve(run)

    def test_format_map_includes_dag_jsonl(self):
        from aiperf.plugin.enums import CustomDatasetType

        assert (
            DatasetResolver._build_format_map()["dag_jsonl"]
            == CustomDatasetType.DAG_JSONL
        )

    def test_counts_dag_roots_for_dag_jsonl(self, tmp_path):
        """Forking datasets (dag_jsonl) should populate dataset_root_count.

        File: s1 (root), s2 (child of s1.forks), s3 (child of s2.spawns),
        s4 (root, referenced by no one). Roots = {s1, s4} -> count=2.
        Non-roots = {s2, s3}.
        """
        import json

        dataset_file = tmp_path / "dag.jsonl"
        lines = [
            {"session_id": "s1", "turns": [{"forks": ["s2"]}]},
            {
                "session_id": "s2",
                "turns": [{"spawns": [{"children": ["s3"]}]}],
            },
            {"session_id": "s3", "turns": []},
            {"session_id": "s4", "turns": []},
        ]
        dataset_file.write_text("\n".join(json.dumps(line) for line in lines) + "\n")

        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[
                {
                    "name": "profiling",
                    "type": "file",
                    "path": str(dataset_file),
                    "format": "dag_jsonl",
                }
            ],
            phases=[
                {
                    "name": "profiling",
                    "type": "concurrency",
                    "requests": 10,
                    "concurrency": 1,
                }
            ],
        )
        run = _make_run(config, artifact_dir=tmp_path / "out")

        DatasetResolver().resolve(run)

        assert run.resolved.dataset_is_forking == {"profiling": True}
        assert run.resolved.dataset_root_count == {"profiling": 2}

    def test_non_forking_dataset_marks_is_forking_false(self, tmp_path):
        """Non-DAG file datasets get is_forking=False, root_count unset."""
        dataset_file = tmp_path / "data.jsonl"
        dataset_file.write_text('{"prompt": "hello"}\n')

        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[{"name": "profiling", "type": "file", "path": str(dataset_file)}],
            phases=[
                {
                    "name": "profiling",
                    "type": "concurrency",
                    "requests": 10,
                    "concurrency": 1,
                }
            ],
        )
        run = _make_run(config, artifact_dir=tmp_path / "out")

        DatasetResolver().resolve(run)

        assert run.resolved.dataset_is_forking == {"profiling": False}
        assert run.resolved.dataset_root_count is None

    def test_burst_gpt_csv_reports_timing_data(self, tmp_path):
        """BurstGPT CSVs always carry a ``Timestamp`` column; the resolver
        must report ``has_timing=True`` so ``--fixed-schedule`` is accepted.

        Regression: the JSONL-only first-record probe in ``_check_timing_data``
        could not parse a CSV header and silently returned False, blocking
        the BurstGPT tutorial's ``aiperf profile … --fixed-schedule`` run.
        """
        dataset_file = tmp_path / "burst_gpt.csv"
        dataset_file.write_text(
            "Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type\n"
            "0.123,gpt-4,512,128,640,chat\n"
            "0.456,gpt-4,300,80,380,chat\n"
        )

        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[
                {
                    "name": "main",
                    "type": "file",
                    "path": str(dataset_file),
                    "format": "burst_gpt_trace",
                }
            ],
            phases=[
                {
                    "name": "profiling",
                    "type": "fixed_schedule",
                }
            ],
        )
        run = _make_run(config, artifact_dir=tmp_path / "out")

        DatasetResolver().resolve(run)

        assert run.resolved.dataset_has_timing_data == {"main": True}
        # Pair with TimingResolver to confirm fixed_schedule validation passes.
        TimingResolver().resolve(run)

    @staticmethod
    def _multi_turn_run(tmp_path: Path, turns: list[dict]) -> BenchmarkRun:
        dataset_file = tmp_path / "multi_turn.jsonl"
        dataset_file.write_text(
            orjson.dumps({"session_id": "session_123", "turns": turns}).decode() + "\n"
        )
        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[
                {
                    "name": "main",
                    "type": "file",
                    "path": str(dataset_file),
                    "format": "multi_turn",
                }
            ],
            phases=[{"name": "profiling", "type": "fixed_schedule"}],
        )
        return _make_run(config, artifact_dir=tmp_path / "out")

    def test_multi_turn_per_turn_timestamps_report_timing_data(self, tmp_path):
        """multi_turn sessions keep their timing on each turn (the loader's
        "Fixed schedule version"), so the top-level probe alone would reject
        ``--fixed-schedule`` for a file that does carry timing."""
        run = self._multi_turn_run(
            tmp_path,
            [
                {"timestamp": 0, "text": "What is deep learning?"},
                {"timestamp": 1000, "text": "Who are you?"},
            ],
        )

        DatasetResolver().resolve(run)

        assert run.resolved.dataset_has_timing_data == {"main": True}
        TimingResolver().resolve(run)

    def test_turn_timestamps_count_only_for_multi_turn(self, tmp_path):
        dataset_file = tmp_path / "turns.jsonl"
        dataset_file.write_text(
            orjson.dumps({"turns": [{"timestamp": 0, "text": "hello"}]}).decode() + "\n"
        )

        multi_turn = DatasetResolver._check_timing_data(
            str(dataset_file), None, CustomDatasetType.MULTI_TURN
        )
        single_turn = DatasetResolver._check_timing_data(
            str(dataset_file), None, CustomDatasetType.SINGLE_TURN
        )

        assert multi_turn is True
        assert single_turn is False

    def test_multi_turn_first_turn_timestamp_then_delay_reports_timing_data(
        self, tmp_path
    ):
        """Only the first turn needs a timestamp; later turns may use a delay."""
        run = self._multi_turn_run(
            tmp_path,
            [
                {"timestamp": 0, "text": "What is deep learning?"},
                {"delay": 500, "text": "Who are you?"},
            ],
        )

        DatasetResolver().resolve(run)

        assert run.resolved.dataset_has_timing_data == {"main": True}
        TimingResolver().resolve(run)

    @staticmethod
    def _inline_multi_turn_run(tmp_path: Path, turns: list[dict]) -> BenchmarkRun:
        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[
                {
                    "name": "main",
                    "type": "file",
                    "format": "multi_turn",
                    "records": [{"session_id": "session_123", "turns": turns}],
                }
            ],
            phases=[{"name": "profiling", "type": "fixed_schedule"}],
        )
        return _make_run(config, artifact_dir=tmp_path / "out")

    def test_inline_multi_turn_per_turn_timestamps_report_timing_data(self, tmp_path):
        """Inline ``records:`` take a separate path from the file probe and must
        apply the same per-turn rule as the equivalent JSONL file."""
        run = self._inline_multi_turn_run(
            tmp_path,
            [
                {"timestamp": 0, "text": "What is deep learning?"},
                {"timestamp": 1000, "text": "Who are you?"},
            ],
        )

        DatasetResolver().resolve(run)

        assert run.resolved.dataset_has_timing_data == {"main": True}
        TimingResolver().resolve(run)

    def test_inline_multi_turn_delay_only_reports_no_timing_data(self, tmp_path):
        run = self._inline_multi_turn_run(
            tmp_path,
            [
                {"delay": 0, "text": "What is deep learning?"},
                {"delay": 1000, "text": "Who are you?"},
            ],
        )

        DatasetResolver().resolve(run)

        assert run.resolved.dataset_has_timing_data == {"main": False}
        with pytest.raises(
            ValueError, match="timestamp on the first turn of each session"
        ):
            TimingResolver().resolve(run)

    @pytest.mark.parametrize(
        "turns",
        [
            param([{"text": "What is deep learning?"}], id="no_timing"),
            param(
                [
                    {"delay": 0, "text": "What is deep learning?"},
                    {"delay": 1000, "text": "Who are you?"},
                ],
                id="delay_only",
            ),
            param(
                [
                    {"text": "What is deep learning?"},
                    {"timestamp": 1000, "text": "Who are you?"},
                ],
                id="timestamp_only_on_later_turn",
            ),
            param(["What is deep learning?"], id="non_dict_turn"),
            param([], id="empty_turns"),
        ],
    )  # fmt: skip
    def test_multi_turn_without_first_turn_timestamp_reports_no_timing_data(
        self, tmp_path, turns
    ):
        """The fixed schedule starts each session at its first turn's
        timestamp, so a delay-only session must be rejected here instead of
        failing in the timing manager after the run has started."""
        run = self._multi_turn_run(tmp_path, turns)

        DatasetResolver().resolve(run)

        assert run.resolved.dataset_has_timing_data == {"main": False}
        with pytest.raises(
            ValueError, match="timestamp on the first turn of each session"
        ):
            TimingResolver().resolve(run)


# ---------------------------------------------------------------------------
# TimingResolver
# ---------------------------------------------------------------------------


class TestTimingResolver:
    def test_sums_durations(self, tmp_path):
        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[
                {
                    "name": "main",
                    "type": "synthetic",
                    "entries": 10,
                    "prompts": {"isl": 32},
                }
            ],
            phases=[
                {
                    "name": "warmup",
                    "type": "concurrency",
                    "duration": 30,
                    "concurrency": 1,
                    "exclude_from_results": True,
                },
                {
                    "name": "profiling",
                    "type": "concurrency",
                    "duration": 120,
                    "concurrency": 4,
                },
            ],
        )
        run = _make_run(config, artifact_dir=tmp_path)

        TimingResolver().resolve(run)

        assert run.resolved.total_expected_duration == 150.0

    def test_includes_grace_periods(self, tmp_path):
        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[
                {
                    "name": "main",
                    "type": "synthetic",
                    "entries": 10,
                    "prompts": {"isl": 32},
                }
            ],
            phases=[
                {
                    "name": "profiling",
                    "type": "concurrency",
                    "duration": 60,
                    "grace_period": 10,
                    "concurrency": 1,
                }
            ],
        )
        run = _make_run(config, artifact_dir=tmp_path)

        TimingResolver().resolve(run)

        assert run.resolved.total_expected_duration == 70.0

    def test_none_when_phase_lacks_duration(self, tmp_path):
        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[
                {
                    "name": "main",
                    "type": "synthetic",
                    "entries": 10,
                    "prompts": {"isl": 32},
                }
            ],
            phases=[
                {
                    "name": "warmup",
                    "type": "concurrency",
                    "duration": 30,
                    "concurrency": 1,
                    "exclude_from_results": True,
                },
                {
                    "name": "profiling",
                    "type": "concurrency",
                    "requests": 100,
                    "concurrency": 4,
                },
            ],
        )
        run = _make_run(config, artifact_dir=tmp_path)

        TimingResolver().resolve(run)

        assert run.resolved.total_expected_duration is None

    def test_fixed_schedule_without_timing_data_rejects_before_runtime(self, tmp_path):
        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[
                {
                    "name": "main",
                    "type": "file",
                    "format": "single_turn",
                    "records": [{"text": "hello"}],
                }
            ],
            phases=[
                {
                    "name": "profiling",
                    "type": "fixed_schedule",
                }
            ],
        )
        run = _make_run(config, artifact_dir=tmp_path)
        run.resolved.dataset_has_timing_data = {"main": False}

        with pytest.raises(ValueError, match="uses fixed_schedule which requires"):
            TimingResolver().resolve(run)

    def test_fixed_schedule_without_timing_metadata_rejects_before_runtime(
        self, tmp_path
    ):
        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[
                {
                    "name": "main",
                    "type": "synthetic",
                    "entries": 10,
                    "prompts": {"isl": 32},
                }
            ],
            phases=[
                {
                    "name": "profiling",
                    "type": "fixed_schedule",
                }
            ],
        )
        run = _make_run(config, artifact_dir=tmp_path)

        with pytest.raises(ValueError, match="could not verify timing data"):
            TimingResolver().resolve(run)

    def test_fixed_schedule_accepts_timed_public_dataset(self, tmp_path):
        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://localhost:8000/v1/chat/completions"]},
            datasets=[
                {
                    "name": "main",
                    "type": "public",
                    "dataset": "exgentic",
                    "entries": 1,
                }
            ],
            phases=[{"name": "profiling", "type": "fixed_schedule"}],
        )
        run = _make_run(config, artifact_dir=tmp_path)

        DatasetResolver().resolve(run)
        TimingResolver().resolve(run)

        assert run.resolved.dataset_has_timing_data == {"main": True}

    def test_single_phase_with_duration(self, run_with_config):
        TimingResolver().resolve(run_with_config)
        assert run_with_config.resolved.total_expected_duration == 60.0


# ---------------------------------------------------------------------------
# build_default_resolver_chain
# ---------------------------------------------------------------------------


class TestBuildDefaultResolverChain:
    def test_returns_chain_with_all_resolvers(self):
        chain = build_default_resolver_chain()
        assert isinstance(chain, ConfigResolverChain)
        assert len(chain._resolvers) == 7

    def test_resolver_order(self):
        chain = build_default_resolver_chain()
        types = [type(r) for r in chain._resolvers]
        # ScenarioResolver sits AFTER DatasetResolver (needs resolved
        # dataset_types for the loader-identity check) and BEFORE TimingResolver
        # (locks per-phase timing_mode / duration before the duration sum).
        assert types == [
            ArtifactDirResolver,
            TokenizerResolver,
            GpuMetricsResolver,
            CommConfigResolver,
            DatasetResolver,
            ScenarioResolver,
            TimingResolver,
        ]

    def test_full_chain_integration(self, run_with_config):
        """Run the full chain on a simple config - no errors."""
        chain = build_default_resolver_chain()
        chain.resolve_all(run_with_config)

        assert run_with_config.resolved.artifact_dir_created is True
        assert run_with_config.resolved.total_expected_duration == 60.0


# ---------------------------------------------------------------------------
# _derive_run_meta — operator vs local layout detection
# ---------------------------------------------------------------------------


class TestDeriveRunMeta:
    """Cover the EPOCH_RE-gated branch in ``_derive_run_meta``.

    Operator layout is ``<base>/<ns>/<name>/<epoch>``; an epoch-shaped leaf
    (matched by ``aiperf.operator.results_layout.EPOCH_RE``) means the parent
    is the AIPerfJob name. A non-epoch leaf is treated as a local-CLI run.
    """

    @pytest.fixture
    def _clear_namespace_env(self, monkeypatch):
        monkeypatch.delenv("AIPERF_NAMESPACE", raising=False)

    def test_operator_layout(self, _clear_namespace_env):
        """Epoch-shaped leaf -> operator layout: epoch=leaf, job_name=parent."""
        from aiperf.config.resolution.resolvers import _derive_run_meta

        meta = _derive_run_meta(Path("/artifacts/myns/myjob/1714000000"))
        assert meta.epoch == "1714000000"
        assert meta.job_name == "myjob"
        assert meta.namespace == ""

    def test_operator_uid_suffixed_run_key_is_operator_layout(
        self, _clear_namespace_env
    ):
        """A 16-digit uid-suffixed run key is the shape the operator emits today."""
        from aiperf.config.resolution.resolvers import _derive_run_meta

        meta = _derive_run_meta(Path("/artifacts/myns/myjob/1714000000123456"))
        assert meta.epoch == "1714000000123456"
        assert meta.job_name == "myjob"

    def test_local_layout(self, _clear_namespace_env):
        """Non-epoch leaf -> local layout: epoch=wall-clock, job_name=leaf."""
        from aiperf.config.resolution.resolvers import _derive_run_meta

        meta = _derive_run_meta(Path("/tmp/llama-3-8b-bench"))
        assert meta.epoch.isdigit()
        assert meta.job_name == "llama-3-8b-bench"
        assert meta.namespace == ""

    def test_local_path_with_short_digit_basename_not_treated_as_operator(
        self, _clear_namespace_env
    ):
        """A local path like /tmp/bench/42 must NOT be misread as operator layout."""
        from aiperf.config.resolution.resolvers import _derive_run_meta

        # 42 is too short to match EPOCH_RE (^\d{9,10}(\d{6})?$) or "legacy".
        meta = _derive_run_meta(Path("/tmp/bench/42"))
        assert meta.job_name == "42"  # leaf used as job_name, NOT parent.
        # epoch is wall-clock seconds, not "42".
        assert meta.epoch.isdigit() and len(meta.epoch) >= 9

    def test_legacy_epoch_match(self, _clear_namespace_env):
        """The literal 'legacy' is a valid EPOCH_RE match (sentinel run dir)."""
        from aiperf.config.resolution.resolvers import _derive_run_meta

        meta = _derive_run_meta(Path("/artifacts/myns/myjob/legacy"))
        assert meta.epoch == "legacy"
        assert meta.job_name == "myjob"

    def test_namespace_from_env(self, monkeypatch):
        from aiperf.config.resolution.resolvers import _derive_run_meta

        monkeypatch.setenv("AIPERF_NAMESPACE", "production")
        meta = _derive_run_meta(Path("/tmp/bench"))
        assert meta.namespace == "production"

    def test_empty_namespace_env_returns_empty(self, monkeypatch):
        from aiperf.config.resolution.resolvers import _derive_run_meta

        monkeypatch.setenv("AIPERF_NAMESPACE", "")
        meta = _derive_run_meta(Path("/tmp/bench"))
        assert meta.namespace == ""


class TestRatePhaseDescriptor:
    """The artifact-dir descriptor for rate phases (poisson/gamma/constant) must
    read the v2 phase field `rate` (NOT the v1 `request_rate`, which v2 renamed),
    or the `request_rate{N}` slug token is silently dropped from the run dir."""

    def _rate_phase(self, request_rate: float = 25.0):
        from aiperf.config.flags.cli_config import CLIConfig
        from aiperf.config.flags.converter import convert_cli_to_aiperf

        cfg = convert_cli_to_aiperf(
            CLIConfig(model_names=["m"], request_rate=request_rate, request_count=20)
        )
        return next(
            p
            for p in cfg.benchmark.phases
            if not getattr(p, "exclude_from_results", False)
        )

    def test_rate_appears_in_descriptor(self):
        phase = self._rate_phase(25.0)
        assert phase.rate == 25.0
        assert "request_rate25.0" in _describe_phase(phase)

    def test_describe_rate_phase_stray_rate_attr_on_non_rate_phase_omits_rate(self):
        """The descriptor must delegate to get_phase_rate (isinstance-gated):
        a rate-shaped attribute on a non-rate phase type must not render a
        request_rate slug token, as raw getattr probing would."""
        phase = ConcurrencyPhase(
            name="profiling", type=PhaseType.CONCURRENCY, concurrency=4, requests=10
        )
        object.__setattr__(phase, "rate", 7.5)
        assert _describe_rate_phase(phase) == "concurrency4"
