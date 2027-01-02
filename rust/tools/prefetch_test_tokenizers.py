#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Warm the Hugging Face tokenizer cache the offline test suites need.

The native CLI e2e (and dry-run streaming) children run with
``HF_HUB_OFFLINE=1`` / ``TRANSFORMERS_OFFLINE=1``
(``crates/test-support/src/supervised_child.rs``): an offline child
loads a tokenizer only from a cache that is already populated, and fails
closed with a cache-miss error otherwise. This script is the single owner of
the model list and of the prefetch that populates that cache, so the suites,
CI and contributors cannot drift apart.

Use it through ``make prefetch-test-tokenizers``; ``make test-e2e`` runs
``--preflight`` first, which fails before compiling when the default model is
absent and warns about the others.

``--check`` / ``--preflight`` perform the presence check with no network access
and no ``transformers`` import: they read the Hugging Face cache layout the way
``crates/core/src/tokenizers/hf_hub.rs`` resolves an offline snapshot.
That keeps the check usable on an offline host and keeps the offline suites
offline. The check deliberately covers only the Hugging Face hub leg: this
prefetch writes that cache, and the native engine's own pinned-revision cache
(``$AIPERF_CACHE_DIR/tokenizers-rust``, whose directory names are keyed by a
BLAKE3 identity) is not reproduced here. A run that resolves from that cache
still works; the preflight just cannot see it, which is why
``TOKENIZER_PREFLIGHT=skip`` exists.

Gated or renamed repositories are reported as ``SKIP`` and do not fail the
prefetch, matching the long-standing CI behaviour: a repository this project
can still name but not download must not break the cache warm for the rest.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

#: The interpreter dependency the cache warm needs. This cache warm is its only
#: consumer; nothing in the project's dependency tree provides it.
TRANSFORMERS_REQUIREMENT = "transformers>=4.56.0"

#: ``openai/gpt-oss-120b`` is ``DEFAULT_MODEL`` — by far the most used, and the
#: one ``make test-e2e`` checks before compiling.
DEFAULT_MODEL = "openai/gpt-oss-120b"

#: Every tokenizer the e2e and nightly CLI suites name, in the order CI has
#: always downloaded them. Keep this list in step with the suites'
#: ``--model``/``--tokenizer`` values, not with a CI file.
DEFAULT_MODELS: tuple[str, ...] = (
    DEFAULT_MODEL,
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

#: ``AutoTokenizer.from_pretrained(model)`` — any callable with that shape.
Loader = Callable[[str], object]


class PrefetchError(Exception):
    """A precondition the cache warm cannot work around."""


def _non_empty(value: str | None) -> str | None:
    return value if value else None


def hub_cache_root(environ: Mapping[str, str] = os.environ) -> Path | None:
    """The Hugging Face hub cache root, or ``None`` when none is configured.

    Mirrors ``hugging_face_hub_cache`` in
    ``crates/core/src/tokenizers/hf_hub.rs``: an explicit
    ``HF_HUB_CACHE``, then the legacy ``HUGGINGFACE_HUB_CACHE``, then
    ``HF_HOME/hub``, then ``XDG_CACHE_HOME`` or ``HOME/.cache`` followed by
    ``huggingface/hub``. Empty values are ignored, and a configured value is
    used verbatim in both readers.
    """
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if (cache := _non_empty(environ.get(name))) is not None:
            return Path(cache)
    if (home := _non_empty(environ.get("HF_HOME"))) is not None:
        return Path(home) / "hub"
    if (xdg := _non_empty(environ.get("XDG_CACHE_HOME"))) is not None:
        return Path(xdg) / "huggingface" / "hub"
    if (user_home := _non_empty(environ.get("HOME"))) is not None:
        return Path(user_home) / ".cache" / "huggingface" / "hub"
    return None


def _is_commit(value: str) -> bool:
    return len(value) == 40 and all(
        character in "0123456789abcdefABCDEF" for character in value
    )


#: Names the native loader accepts besides ``tokenizer.json``
#: (``TIKTOKEN_MODEL_FILENAMES`` in ``crates/core/src/tokenizers/tiktoken.rs``),
#: plus any ``*.tiktoken`` file. ``vocab.json``/``vocab.txt`` are deliberately
#: absent: the native loader does not accept them on their own, so accepting
#: them here would approve a snapshot the run then rejects at preparation.
NATIVE_TOKENIZER_FILES: tuple[str, ...] = ("tiktoken.model", "tokenizer.model")


def _has_native_tokenizer(snapshot: Path) -> bool:
    """Whether ``snapshot`` holds an artifact the native loader can parse."""
    if (snapshot / "tokenizer.json").is_file():
        return True
    if any((snapshot / name).is_file() for name in NATIVE_TOKENIZER_FILES):
        return True
    try:
        return any(
            entry.is_file() and entry.suffix.lower() == ".tiktoken"
            for entry in snapshot.iterdir()
        )
    except OSError:
        return False


def cached_snapshot(model: str, cache: Path) -> Path | None:
    """The cached snapshot directory for ``model``'s ``main`` revision.

    The offline lookup the native tokenizer lane performs: ``refs/main`` names a
    commit and ``snapshots/<commit>`` must be a directory. This check goes one
    step further and requires a tokenizer artifact inside it, so an interrupted
    download is reported as missing instead of letting the preflight approve a
    run that will fail while loading. It still does not parse the artifact.
    """
    model_dir = cache / f"models--{model.replace('/', '--')}"
    try:
        commit = (model_dir / "refs" / "main").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        # A corrupt or unreadable ref is a cache miss, not a traceback: the
        # native resolver converts the same read failure into a miss.
        return None
    if not _is_commit(commit):
        return None
    snapshot = model_dir / "snapshots" / commit
    if not snapshot.is_dir():
        return None
    # A directory alone is not a usable tokenizer: an interrupted download
    # leaves it behind empty, and the native loader rejects it at preparation.
    return snapshot if _has_native_tokenizer(snapshot) else None


def missing_models(
    models: Iterable[str], environ: Mapping[str, str] = os.environ
) -> list[str]:
    """The selected models whose snapshot is absent from the cache."""
    cache = hub_cache_root(environ)
    if cache is None:
        return list(models)
    return [model for model in models if cached_snapshot(model, cache) is None]


def prefetch(
    models: Sequence[str],
    load: Loader,
    report: Callable[[str], None] = print,
) -> list[str]:
    """Populate the cache for ``models``; return the ones that were cached.

    A repository that cannot be downloaded — gated, renamed, or otherwise
    unavailable — is reported as ``SKIP`` and does not abort the remaining
    models. That is the behaviour CI has always had: a single unreachable
    repository must not cost the suite every other tokenizer.
    """
    cached: list[str] = []
    for model in models:
        try:
            load(model)
        except Exception as error:  # noqa: BLE001 - any download failure is a SKIP here
            report(f"SKIP {model}: {error}")
            continue
        report(f"cached {model}")
        cached.append(model)
    return cached


#: A PEP 440 pre-release tail (``rc1``, ``a2``, ``dev0``, ...) sorts below the
#: release it decorates; a local version (``+local``) does not.
PRERELEASE_TAIL = re.compile(r"(?i)(?:a|b|rc|alpha|beta|pre|preview|dev)\d*$")


def _version_key(version: str) -> tuple[tuple[int, int, int], int]:
    """A comparable key for a release and whether it is a pre-release.

    The numeric release components decide first, padded to three so ``4.56``
    and ``4.56.0`` compare equal. A local build tag (``+local``) is ignored:
    PEP 440 orders it above the plain release, so it still satisfies a ``>=``.
    A pre-release tail sorts *below* the release it decorates, so
    ``4.56.0rc1`` must not satisfy ``transformers>=4.56.0``.
    """
    release = version.split("+", 1)[0].split("-", 1)[0]
    is_prerelease = -1 if PRERELEASE_TAIL.search(release) else 0
    parts: list[int] = []
    for component in release.split(".")[:3]:
        match = re.match(r"\d+", component)
        parts.append(int(match.group()) if match else 0)
    return (tuple((parts + [0, 0, 0])[:3]), is_prerelease)  # type: ignore[return-value]


def _requirement_minimum() -> tuple[tuple[int, int, int], int]:
    """The minimum ``transformers`` version named by the requirement."""
    spec = TRANSFORMERS_REQUIREMENT.split(">=", 1)[-1]
    return _version_key(spec)


def _installed_transformers_version() -> str | None:
    """The installed ``transformers`` version, or ``None`` when not installed."""
    try:
        from importlib.metadata import version

        return version("transformers")
    except Exception:  # noqa: BLE001 - absent metadata is the import error's job
        return None


def _outdated_transformers() -> str | None:
    """The installed ``transformers`` version when it is below the pin.

    The no-uv install path and a hand-managed environment can both leave an
    older release importable; loading a suite tokenizer with it would turn into
    a tolerated ``SKIP`` and a "successful" warm that never satisfied the pin.
    """
    installed = _installed_transformers_version()
    if installed is None:
        return None
    if _version_key(installed) < _requirement_minimum():
        return installed
    return None


def _requirement_satisfied() -> bool:
    """Whether the environment already provides the pinned ``transformers``.

    Used by the Makefile to skip an install that would fail on an
    externally-managed (PEP 668) interpreter for no reason.
    """
    installed = _installed_transformers_version()
    return installed is not None and _outdated_transformers() is None


def _default_loader() -> Loader:
    try:
        from transformers import AutoTokenizer
    except ImportError as error:  # pragma: no cover - exercised through the seam
        raise PrefetchError(
            f"'{TRANSFORMERS_REQUIREMENT}' is required to warm the tokenizer cache: {error}. "
            "Run 'make prefetch-test-tokenizers', which installs it."
        ) from error
    if (outdated := _outdated_transformers()) is not None:
        raise PrefetchError(
            f"'transformers=={outdated}' is installed but {TRANSFORMERS_REQUIREMENT} is required. "
            "Run 'make prefetch-test-tokenizers', which upgrades it."
        )
    return AutoTokenizer.from_pretrained


def _check(
    models: Sequence[str],
    environ: Mapping[str, str],
    report: Callable[[str], None],
    *,
    require_default: bool = False,
) -> int:
    cache = hub_cache_root(environ)
    if cache is None:
        report(
            "MISSING cache: no Hugging Face cache root "
            "(HF_HUB_CACHE/HUGGINGFACE_HUB_CACHE/HF_HOME/XDG_CACHE_HOME/HOME)"
        )
        return 1
    absent = [model for model in models if cached_snapshot(model, cache) is None]
    for model in models:
        report(("MISSING " if model in absent else "ok ") + model)
    if not absent:
        return 0
    if require_default and DEFAULT_MODEL not in absent:
        # The default model — the one essentially every e2e names — is warm.
        # Missing others may only fail tests this run does not select, so warn
        # instead of blocking the compile. A run that does name one still fails
        # loudly at preparation.
        report(
            "WARNING: the models marked MISSING above are not prefetched; "
            "tests that name them will fail until they download."
        )
        return 0
    report(
        "The offline test suites need these tokenizers resident. "
        "Run 'make prefetch-test-tokenizers' first."
    )
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Warm the Hugging Face tokenizer cache the offline test suites need.",
        epilog=(
            "Run 'make prefetch-test-tokenizers' to prefetch, and "
            "'make test-e2e' to run the suites that need this cache."
        ),
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        metavar="NAME",
        help="Prefetch/check only this model (repeatable). Defaults to the full suite list.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only report whether the selected models are cached; no network, no imports.",
    )
    parser.add_argument(
        "--check-default",
        action="store_true",
        help=f"Check only {DEFAULT_MODEL}; exit non-zero when it is absent.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help=(
            "Check every selected model, but fail only when "
            f"{DEFAULT_MODEL} is absent (the make test-e2e gate)."
        ),
    )
    parser.add_argument(
        "--print-requirement",
        action="store_true",
        help="Print the pinned transformers requirement and exit.",
    )
    parser.add_argument(
        "--requirement-satisfied",
        action="store_true",
        help=(
            "Exit 0 when the installed transformers already meets the pin; "
            "no install, no network."
        ),
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    environ: Mapping[str, str] = os.environ,
    loader: Loader | None = None,
    report: Callable[[str], None] = print,
) -> int:
    arguments = build_parser().parse_args(argv)
    modes = [arguments.check, arguments.check_default, arguments.preflight]
    if sum(modes) > 1:
        report("ERROR: --check, --check-default and --preflight are mutually exclusive")
        return 2
    if arguments.print_requirement:
        report(TRANSFORMERS_REQUIREMENT)
        return 0
    if arguments.requirement_satisfied:
        return 0 if _requirement_satisfied() else 1
    models = tuple(arguments.models) if arguments.models else DEFAULT_MODELS
    if arguments.check_default:
        models = (DEFAULT_MODEL,)
    if arguments.check or arguments.check_default:
        return _check(models, environ, report)
    if arguments.preflight:
        # The gate `make test-e2e` relies on must always cover the default
        # model, even when a narrower selection is passed for the rest.
        if DEFAULT_MODEL not in models:
            models = (DEFAULT_MODEL, *models)
        return _check(models, environ, report, require_default=True)
    try:
        load = loader if loader is not None else _default_loader()
    except PrefetchError as error:
        report(f"ERROR: {error}")
        return 2
    prefetch(models, load, report)
    # A SKIP is a tolerated outcome for gated/renamed repositories, but a cold
    # cache that leaves the default model absent must be visible, not silent.
    if missing_models(models, environ):
        report(
            "WARNING: some selected tokenizers are still absent from the cache; "
            "offline runs that name them will fail until they download."
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
