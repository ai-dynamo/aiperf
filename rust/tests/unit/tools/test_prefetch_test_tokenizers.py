# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline tokenizer prefetch: pinned list, tolerant download, offline check."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tools import prefetch_test_tokenizers as prefetch

COMMIT = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"


def _write_cached(cache: Path, model: str, commit: str = COMMIT) -> Path:
    model_dir = cache / f"models--{model.replace('/', '--')}"
    (model_dir / "refs").mkdir(parents=True, exist_ok=True)
    (model_dir / "refs" / "main").write_text(commit, encoding="utf-8")
    snapshot = model_dir / "snapshots" / commit
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
    return snapshot


def test_default_models_are_pinned_in_order() -> None:
    # The list is the contract shared by CI and contributors; reordering or
    # dropping a name must be a deliberate edit here.
    assert prefetch.DEFAULT_MODELS == (
        "openai/gpt-oss-120b",
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen2.5-32B-Instruct",
        "Qwen/Qwen2.5-Coder-32B-Instruct",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "microsoft/phi-4",
        "microsoft/Phi-4-reasoning",
        "mistralai/Mixtral-8x7B-Instruct-v0.1",
        "nvidia/llama-3.1-nemotron-70b-instruct",
        "nomic-ai/nomic-embed-text-v1.5",
        "gpt2",
        "bert-base-uncased",
    )
    assert prefetch.DEFAULT_MODELS[0] == prefetch.DEFAULT_MODEL


def test_prefetch_reports_each_model_and_tolerates_a_skip() -> None:
    attempted: list[str] = []
    lines: list[str] = []

    def load(model: str) -> object:
        attempted.append(model)
        if model == "gated/model":
            raise RuntimeError("gated repo")
        return object()

    cached = prefetch.prefetch(["gated/model", "ok/model"], load, lines.append)

    assert attempted == ["gated/model", "ok/model"]
    assert cached == ["ok/model"]
    assert lines == ["SKIP gated/model: gated repo", "cached ok/model"]


def test_cache_root_precedence_matches_the_native_lookup() -> None:
    assert prefetch.hub_cache_root({"HF_HUB_CACHE": "/hub"}) == Path("/hub")
    assert prefetch.hub_cache_root({"HUGGINGFACE_HUB_CACHE": "/hf-cache"}) == Path(
        "/hf-cache"
    )
    # HF_HUB_CACHE wins over HUGGINGFACE_HUB_CACHE, exactly like hf_hub.rs.
    assert prefetch.hub_cache_root(
        {"HF_HUB_CACHE": "/hub", "HUGGINGFACE_HUB_CACHE": "/hf-cache"}
    ) == Path("/hub")
    assert prefetch.hub_cache_root({"HF_HOME": "/hf-home"}) == Path("/hf-home/hub")
    assert prefetch.hub_cache_root({"XDG_CACHE_HOME": "/xdg"}) == Path(
        "/xdg/huggingface/hub"
    )
    assert prefetch.hub_cache_root({"HOME": "/user"}) == Path(
        "/user/.cache/huggingface/hub"
    )
    # Empty values are ignored exactly like the native `non_empty` helper.
    assert prefetch.hub_cache_root({}) is None


def test_cached_snapshot_requires_a_hex_ref_a_snapshot_directory_and_an_artifact(
    tmp_path: Path,
) -> None:
    assert prefetch.cached_snapshot("org/model", tmp_path) is None

    model_dir = tmp_path / "models--org--model"
    (model_dir / "refs").mkdir(parents=True)
    (model_dir / "refs" / "main").write_text("not-a-commit", encoding="utf-8")
    assert prefetch.cached_snapshot("org/model", tmp_path) is None

    (model_dir / "refs" / "main").write_text(COMMIT, encoding="utf-8")
    assert prefetch.cached_snapshot("org/model", tmp_path) is None

    # An interrupted download leaves the directory but no tokenizer artifact.
    (model_dir / "snapshots" / COMMIT).mkdir(parents=True)
    assert prefetch.cached_snapshot("org/model", tmp_path) is None

    (model_dir / "snapshots" / COMMIT / "tokenizer.json").write_text(
        "{}", encoding="utf-8"
    )
    assert prefetch.cached_snapshot("org/model", tmp_path) == (
        model_dir / "snapshots" / COMMIT
    )


def test_unreadable_ref_is_a_cache_miss_not_a_traceback(tmp_path: Path) -> None:
    model_dir = tmp_path / "models--org--model"
    (model_dir / "refs").mkdir(parents=True)
    (model_dir / "refs" / "main").write_bytes(b"\xff\xfe\x00")
    assert prefetch.cached_snapshot("org/model", tmp_path) is None


def test_check_is_offline_and_reports_missing_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A check must never import transformers: the offline suites stay offline.
    monkeypatch.setitem(sys.modules, "transformers", None)
    _write_cached(tmp_path, "present/model")
    lines: list[str] = []

    exit_code = prefetch.main(
        ["--check", "--model", "present/model", "--model", "absent/model"],
        environ={"HF_HUB_CACHE": str(tmp_path)},
        report=lines.append,
    )

    assert exit_code == 1
    assert lines == [
        "ok present/model",
        "MISSING absent/model",
        "The offline test suites need these tokenizers resident. "
        "Run 'make prefetch-test-tokenizers' first.",
    ]


def test_check_default_only_checks_the_default_model(tmp_path: Path) -> None:
    _write_cached(tmp_path, prefetch.DEFAULT_MODEL)
    lines: list[str] = []

    exit_code = prefetch.main(
        ["--check-default"],
        environ={"HF_HUB_CACHE": str(tmp_path)},
        report=lines.append,
    )

    assert exit_code == 0
    assert lines == [f"ok {prefetch.DEFAULT_MODEL}"]


def test_check_default_fails_when_the_default_model_is_absent(tmp_path: Path) -> None:
    lines: list[str] = []
    exit_code = prefetch.main(
        ["--check-default"],
        environ={"HF_HUB_CACHE": str(tmp_path)},
        report=lines.append,
    )
    assert exit_code == 1
    assert lines[0] == f"MISSING {prefetch.DEFAULT_MODEL}"


def test_prefetch_uses_the_injected_loader_and_model_selection() -> None:
    seen: list[str] = []
    lines: list[str] = []

    exit_code = prefetch.main(
        ["--model", "one/model", "--model", "two/model"],
        environ={"HF_HUB_CACHE": "/nonexistent"},
        loader=seen.append,
        report=lines.append,
    )

    assert exit_code == 0
    assert seen == ["one/model", "two/model"]
    # Nothing was actually written, so the closing warning is honest.
    assert any(line.startswith("WARNING:") for line in lines)


def test_missing_transformers_is_an_actionable_prefetch_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable() -> prefetch.Loader:
        raise prefetch.PrefetchError(
            f"'{prefetch.TRANSFORMERS_REQUIREMENT}' is required to warm the "
            "tokenizer cache. Run 'make prefetch-test-tokenizers', which installs it."
        )

    monkeypatch.setattr(prefetch, "_default_loader", unavailable)
    lines: list[str] = []

    exit_code = prefetch.main(["--model", "one/model"], report=lines.append)

    assert exit_code == 2
    assert "make prefetch-test-tokenizers" in lines[0]


def test_check_modes_are_mutually_exclusive() -> None:
    lines: list[str] = []
    assert prefetch.main(["--check", "--check-default"], report=lines.append) == 2
    assert "mutually exclusive" in lines[0]


def test_preflight_fails_when_the_default_model_is_absent(tmp_path: Path) -> None:
    lines: list[str] = []
    exit_code = prefetch.main(
        ["--preflight", "--model", "other/model"],
        environ={"HF_HUB_CACHE": str(tmp_path)},
        report=lines.append,
    )
    # The default model is always part of the preflight contract, even when a
    # narrower selection is asked for, because `make test-e2e` depends on it.
    assert exit_code == 1
    assert f"MISSING {prefetch.DEFAULT_MODEL}" in lines


def test_preflight_warns_instead_of_failing_on_non_default_misses(
    tmp_path: Path,
) -> None:
    _write_cached(tmp_path, prefetch.DEFAULT_MODEL)
    lines: list[str] = []
    exit_code = prefetch.main(
        ["--preflight"],
        environ={"HF_HUB_CACHE": str(tmp_path)},
        report=lines.append,
    )
    assert exit_code == 0
    assert f"ok {prefetch.DEFAULT_MODEL}" in lines
    assert any(line.startswith("MISSING ") for line in lines)
    assert any(line.startswith("WARNING:") for line in lines)


def test_preflight_passes_when_every_model_is_cached(tmp_path: Path) -> None:
    for model in prefetch.DEFAULT_MODELS:
        _write_cached(tmp_path, model)
    lines: list[str] = []
    exit_code = prefetch.main(
        ["--preflight"], environ={"HF_HUB_CACHE": str(tmp_path)}, report=lines.append
    )
    assert exit_code == 0
    assert all(line.startswith("ok ") for line in lines)


def test_print_requirement_is_the_single_owner_of_the_pin() -> None:
    lines: list[str] = []
    assert prefetch.main(["--print-requirement"], report=lines.append) == 0
    assert lines == [prefetch.TRANSFORMERS_REQUIREMENT]


def test_artifact_predicate_matches_the_native_loader(tmp_path: Path) -> None:
    # `vocab.json`/`vocab.txt` alone are not native-loadable (hf_hub.rs +
    # tiktoken.rs): accepting them would approve a run that then fails.
    snapshot = tmp_path / "vocab-only"
    snapshot.mkdir()
    (snapshot / "vocab.json").write_text("{}", encoding="utf-8")
    assert prefetch._has_native_tokenizer(snapshot) is False

    (snapshot / "tiktoken.model").write_text("{}", encoding="utf-8")
    assert prefetch._has_native_tokenizer(snapshot) is True

    other = tmp_path / "qwen"
    other.mkdir()
    (other / "qwen.tiktoken").write_text("{}", encoding="utf-8")
    assert prefetch._has_native_tokenizer(other) is True

    empty = tmp_path / "empty"
    empty.mkdir()
    assert prefetch._has_native_tokenizer(empty) is False


def test_version_parsing_follows_pep440_ordering() -> None:
    # A local build tag must not make a satisfying release look outdated.
    assert prefetch._version_key("4.56.0+local") == prefetch._version_key("4.56.0")
    assert prefetch._version_key("4.56") == prefetch._version_key("4.56.0")
    # A pre-release sorts below the release it decorates.
    assert prefetch._version_key("4.56.0rc1") < prefetch._version_key("4.56.0")
    assert prefetch._version_key("4.56.0.dev0") < prefetch._version_key("4.56.0")
    assert prefetch._version_key("4.55.9") < prefetch._requirement_minimum()
    assert prefetch._version_key("4.56.1") > prefetch._requirement_minimum()


def test_prerelease_does_not_satisfy_the_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda _: "4.56.0rc1")
    assert prefetch._outdated_transformers() == "4.56.0rc1"

    monkeypatch.setattr(importlib.metadata, "version", lambda _: "4.56.0+local")
    assert prefetch._outdated_transformers() is None


def test_outdated_transformers_is_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda _: "4.30.0")
    assert prefetch._outdated_transformers() == "4.30.0"

    monkeypatch.setattr(importlib.metadata, "version", lambda _: "4.56.0")
    assert prefetch._outdated_transformers() is None


def test_requirement_satisfied_skips_an_unnecessary_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A current install means the Makefile must not run pip (PEP 668 hosts).
    monkeypatch.setattr(prefetch, "_installed_transformers_version", lambda: "4.56.0")
    assert prefetch.main(["--requirement-satisfied"]) == 0

    monkeypatch.setattr(prefetch, "_installed_transformers_version", lambda: "4.30.0")
    assert prefetch.main(["--requirement-satisfied"]) == 1

    monkeypatch.setattr(prefetch, "_installed_transformers_version", lambda: None)
    assert prefetch.main(["--requirement-satisfied"]) == 1
