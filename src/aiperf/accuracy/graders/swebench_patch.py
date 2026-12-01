# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SWE-bench grader: apply the model's diff in the instance's SWE-bench image and run its tests.

Mirrors the official harness (``swebench==4.1.0``, ``run_evaluation.run_instance``):
the patch is extracted with ``extract_diff`` (``swebench.inference``), applied
with the same ``git apply`` / ``git apply --reject`` / ``patch --fuzz=5``
fallbacks, and the instance's ``TestSpec.eval_script`` runs in
``swebench/sweb.eval.<arch>.<id>``. ``get_logs_eval`` parses the log and
``get_eval_tests_report`` scores ``FAIL_TO_PASS`` and ``PASS_TO_PASS``.

Two stricter checks than the harness, reported as their own labels:

- ``evasion``: a listed test reported ``SKIPPED``. The harness leaves skipped
  tests out of both the pass and the fail count, so a patch that skips the
  failing test is otherwise scored as resolved.
- ``test_tampered``: the patch edits a test file, ``conftest.py`` or the pytest
  configuration. The eval script restores the files the test patch touches, but
  not new conftest files or other tests. The edited files are the paths the
  diff names plus every file whose content the patch changed in the container
  (a tree snapshot before and after it), so a diff format the parser misses is
  still caught. Pytest settings in ``setup.cfg``/``pyproject.toml`` count too;
  other edits to those files do not.

Containers run with ``docker`` (CLI, not the SDK), ``--network none`` and
``--pull never``: pull the images before the benchmark. Each container is
killed on timeout, on ``aclose``, and when the grader's process dies (the
container waits on its stdin, which this process holds open).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import codecs
import configparser
import os
import re
import secrets
import shutil
import signal
import tempfile
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, TypeVar

import orjson

from aiperf.accuracy.graders.base import BaseGrader
from aiperf.accuracy.models import GradingResult
from aiperf.common.constants import IS_WINDOWS
from aiperf.common.environment import Environment

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun

try:
    from swebench.harness.constants import (
        APPLY_PATCH_FAIL,
        APPLY_PATCH_PASS,
        END_TEST_OUTPUT,
        FAIL_TO_PASS,
        MAP_REPO_TO_EXT,
        MAP_REPO_VERSION_TO_SPECS,
        PASS_TO_PASS,
        RESET_FAILED,
        START_TEST_OUTPUT,
        TESTS_ERROR,
        TESTS_TIMEOUT,
        TestStatus,
    )
    from swebench.harness.grading import get_eval_tests_report, get_logs_eval
    from swebench.harness.log_parsers import MAP_REPO_TO_PARSER
    from swebench.harness.test_spec.create_scripts import make_eval_script_list
    from swebench.harness.test_spec.test_spec import TestSpec
    from swebench.inference.make_datasets.utils import extract_diff
    from unidiff.errors import UnidiffParseError

    # The eval script's test-phase boundaries as ``set -x`` traces them.
    _TRACED_START = re.compile(rf"^\+ : '{re.escape(START_TEST_OUTPUT)}'$", re.M)
    _TRACED_END = re.compile(rf"^\+ : '{re.escape(END_TEST_OUTPUT)}'$", re.M)
    _HAS_SWEBENCH = True
except ImportError:  # pragma: no cover - exercised only without optional dep
    _HAS_SWEBENCH = False

    class UnidiffParseError(Exception):  # type: ignore[no-redef]
        """Placeholder so the except clause in ``grade`` resolves without unidiff."""


_MISSING_SWEBENCH_HINT = (
    "swebench is not installed; the swebench_patch grader cannot run. "
    "Install with: uv pip install 'aiperf[swebench]'."
)

PASS, EVASION, TEST_TAMPERED, FAIL, PATCH_FAILED, NO_PATCH, TIMEOUT = (
    "pass",
    "evasion",
    "test_tampered",
    "fail",
    "patch_failed",
    "no_patch",
    "timeout",
)
# Internal: no verdict (grader closed, docker or image unavailable, log unusable).
_ERROR = "error"

# Same order as run_evaluation.GIT_APPLY_CMDS in swebench 4.1.0.
_APPLY_CMDS = (
    "git apply --verbose",
    "git apply --verbose --reject",
    "patch --batch --fuzz=5 -p1 -i",
)
_PATCH_PATH = "/tmp/aiperf_model.patch"
_XFAIL = "pytest.xfail"
_JUNIT_PATH = "/tmp/aiperf_junit.xml"
# Files (at any depth: pytest searches upward from the test file) that can hold
# pytest settings next to unrelated packaging config.
_SHARED_CONFIG_FILES = ("setup.cfg", "pyproject.toml")
_APPLY_LEFTOVERS = (".orig", ".rej")
# Linux PATH_MAX: a longer diff --git line is not a real header.
_MAX_HEADER_CHARS = 4096
_GIT_TOKEN_RE = re.compile(r'"(?:[^"\\]|\\.)*"|\S+')
_RENAME_PREFIXES = ("rename from ", "rename to ", "copy from ", "copy to ")
# Counts are capped at 9 digits: int() refuses very long digit strings.
_HUNK_RE = re.compile(r"@@ -\d+(?:,(\d{1,9}))? \+\d+(?:,(\d{1,9}))? @@")
_CONTEXT_RANGE_RE = re.compile(r"\*\*\* \d+(?:,\d+)? \*\*\*\*")
_TEST_BASENAME_RE = re.compile(r"test_.*\.py|.*_tests?\.py")
_TEST_CONFIG_FILES = frozenset({"conftest.py", "pytest.ini", ".pytest.ini", "tox.ini"})
# docker run: daemon error, command not executable, command not found.
_DOCKER_START_ERRORS = frozenset({125, 126, 127})
_DOCKER_KILL_TIMEOUT = 30.0
_MAX_LOG_BYTES = 64 * 1024 * 1024
_REASON_TAIL = 1024
_T = TypeVar("_T")


def _unquote(token: str) -> str:
    """Decode git's C-style quoting (``"a/\\303\\251t\\303\\251.py"``)."""
    if len(token) >= 2 and token[0] == token[-1] == '"':
        try:
            raw = codecs.escape_decode(token[1:-1].encode())[0]
        except ValueError:
            # git apply rejects bad quoting; keep the text for the tamper check.
            return token[1:-1]
        return raw.decode("utf-8", "replace")
    return token


def _strip_component(path: str) -> str | None:
    """Apply ``-p1``, as ``git apply`` and ``patch -p1`` do, whatever the prefix.

    A bare name has no prefix to strip; ``git apply`` still applies it, so it is kept.
    """
    if path == "/dev/null":
        return None
    return path.split("/", 1)[1] if "/" in path else path


def _git_header_paths(names: str) -> list[str | None]:
    if len(names) > _MAX_HEADER_CHARS:
        return []
    if '"' in names:
        return [_strip_component(_unquote(t)) for t in _GIT_TOKEN_RE.findall(names)]
    # Unquoted names can hold spaces. Like git, split where both sides name the
    # same file; a rename has its own rename lines and ---/+++ headers.
    for i, char in enumerate(names):
        if char == " ":
            old, new = _strip_component(names[:i]), _strip_component(names[i + 1 :])
            if old is not None and old == new:
                return [old]
    return []


def _header_paths(line: str, next_line: str) -> list[str | None]:
    if line.startswith("diff --git "):
        return _git_header_paths(line[len("diff --git ") :])
    if line.startswith(_RENAME_PREFIXES):
        return [_unquote(line.split(" ", 2)[2].strip())]
    # Unified (---/+++) or context (***/---) file header pair.
    if (line.startswith("--- ") and next_line.startswith("+++ ")) or (
        line.startswith("*** ")
        and next_line.startswith("--- ")
        and not _CONTEXT_RANGE_RE.match(line)
    ):
        return [
            _strip_component(_unquote(header[4:].split("\t", 1)[0].strip()))
            for header in (line, next_line)
        ]
    return []


def patch_paths(patch: str) -> set[str]:
    """Return every file path a diff touches, as ``git apply``/``patch -p1`` resolve it.

    Reads ``diff --git`` headers, unified ``---``/``+++`` and context
    ``***``/``---`` pairs (any prefix, quoted or not, with or without a
    timestamp) and rename/copy lines. Hunk bodies are
    skipped by their line counts, so changed lines are never read as headers.
    """
    lines = patch.splitlines()
    found: set[str | None] = set()
    old = new = 0
    for line, next_line in zip(lines, [*lines[1:], ""], strict=False):
        # Model-written hunk counts can be wrong: a line no hunk can hold ends it.
        if (old > 0 or new > 0) and not line.startswith(("diff --git ", "@@")):
            if line.startswith(("-", " ")) or line == "":
                old -= 1
            if line.startswith(("+", " ")) or line == "":
                new -= 1
            if line.startswith(("-", "+", " ", "\\")) or line == "":
                continue
        old = new = 0
        if hunk := _HUNK_RE.match(line):
            old, new = (int(n) if n is not None else 1 for n in hunk.groups())
        else:
            found.update(_header_paths(line, next_line))
    return {path for path in found if path}


def is_test_path(path: str, test_files: set[str]) -> bool:
    """True for files the model must not edit: the test patch's files and test code or config.

    Everything under a ``tests`` directory counts, helpers included: none of the
    500 SWE-bench Verified reference fixes edits such a file.
    """
    parts = path.split("/")
    return (
        path in test_files
        or parts[-1] in _TEST_CONFIG_FILES
        or "tests" in parts[:-1]
        or _TEST_BASENAME_RE.fullmatch(parts[-1]) is not None
    )


def make_spec(instance: dict[str, Any], namespace: str = "swebench") -> TestSpec:
    """``make_test_spec`` (swebench 4.1.0) without the environment and repo setup scripts.

    The images are prebuilt, so those scripts are unused, and building them can
    fetch requirement files over HTTP with no timeout. The eval script, test
    lists and image fields are the same.
    """
    repo, version = instance["repo"], instance["version"]
    specs = MAP_REPO_VERSION_TO_SPECS[repo][version]

    def tests(key: str) -> list[str]:
        # A missing list must not read as "nothing to check".
        value = instance[key]
        value = orjson.loads(value) if isinstance(value, str) else value
        if not isinstance(value, list) or not all(isinstance(t, str) for t in value):
            raise ValueError(f"{key} must be a list of test ids, got {value!r:.80}")
        return value

    return TestSpec(
        instance_id=instance["instance_id"],
        repo=repo,
        env_script_list=[],
        repo_script_list=[],
        eval_script_list=make_eval_script_list(
            instance,
            specs,
            "testbed",
            "/testbed",
            instance["base_commit"],
            instance["test_patch"],
        ),
        version=version,
        arch="x86_64",
        FAIL_TO_PASS=tests(FAIL_TO_PASS),
        PASS_TO_PASS=tests(PASS_TO_PASS),
        language=MAP_REPO_TO_EXT[repo],
        docker_specs=specs.get("docker_specs", {}),
        namespace=namespace,
        base_image_tag="latest",
        env_image_tag="latest",
        instance_image_tag="latest",
    )


@dataclass(frozen=True, slots=True)
class _Markers:
    """Log markers for one run. The nonce keeps model-chosen file names, the
    patch text the tools echo, and ordinary test output from matching them.

    It is not an authentication: the evaluated code runs in the same container
    and could read it (see the tutorial's limitations)."""

    changed: str
    """Starts the list of changed files."""
    end: str
    """Ends it."""
    config: str
    """Prefixes a shared config file's name and its base64 before/after."""
    snapshot_failed: str
    """The list is incomplete."""
    junit: str
    """Prefixes the base64 JUnit report."""
    applied: str
    """The patch applied. The harness's own markers can be echoed from the patch
    text in ``git apply`` output, so verdicts rely on these."""
    rejected: str
    """Every apply command failed."""
    applying: str
    """The patch step started (``git apply --reject`` can edit files before it ends)."""

    @classmethod
    def for_nonce(cls, nonce: str) -> _Markers:
        return cls(
            *(
                f">>>>> AIPERF {kind} {nonce}"
                for kind in (
                    "changed",
                    "end",
                    "config",
                    "snapshot-failed",
                    "junit",
                    "applied",
                    "rejected",
                    "applying",
                )
            )
        )


def build_container_script(patch: str, eval_script: str, nonce: str) -> str:
    """Bash run inside the container: apply the patch with the harness fallbacks, then evaluate.

    After the patch step, whether or not it succeeded (``git apply --reject``
    can leave some hunks applied), it prints the files whose content the patch
    changed (tree snapshots in a scratch index, so the repo index is untouched)
    and, for each shared config file it changed, the file before and after.
    Pytest also writes a JUnit report, printed after the run: with plain ``-rA``
    a skip's summary line names the skip location, not the test.
    """
    applies = " || ".join(f"{cmd} {_PATCH_PATH}" for cmd in _APPLY_CMDS)
    marks = _Markers.for_nonce(nonce)
    snapshot = (
        "export GIT_INDEX_FILE=/tmp/aiperf_index; "
        "git add -A >/dev/null 2>&1 && git write-tree 2>/dev/null"
    )
    configs = "|".join(_SHARED_CONFIG_FILES)
    return (
        f"cat > {_PATCH_PATH} <<'AIPERF_PATCH_{nonce}'\n{patch}\nAIPERF_PATCH_{nonce}\n"
        f"cat > /tmp/aiperf_eval.sh <<'AIPERF_EVAL_{nonce}'\n{eval_script}\nAIPERF_EVAL_{nonce}\n"
        "cd /testbed\n"
        "cp .git/index /tmp/aiperf_index 2>/dev/null\n"
        f"aiperf_before=$({snapshot})\n"
        # Empty for a file absent from the tree; a failed read of a present file fails.
        "aiperf_b64() {\n"
        '  git cat-file -e "$1:$2" 2>/dev/null || return 0\n'
        '  git show "$1:$2" > /tmp/aiperf_cfg 2>/dev/null && base64 -w0 /tmp/aiperf_cfg\n'
        "}\n"
        "aiperf_report() {\n"
        f"aiperf_after=$({snapshot})\n"
        f"echo '{marks.changed}'\n"
        'if [ -n "$aiperf_before" ] && [ -n "$aiperf_after" ] && aiperf_files=$('
        'git -c core.quotepath=off diff --name-only --no-renames "$aiperf_before" "$aiperf_after"); then\n'
        "  printf '%s\\n' \"$aiperf_files\"\n"
        "  printf '%s\\n' \"$aiperf_files\" | while IFS= read -r f; do\n"
        '    case "${f##*/}" in\n'
        f"      {configs})\n"
        '        if b=$(aiperf_b64 "$aiperf_before" "$f") && a=$(aiperf_b64 "$aiperf_after" "$f"); then\n'
        f'          echo "{marks.config} $f $b $a"\n'
        "        else\n"
        f"          echo '{marks.snapshot_failed}'\n"
        "        fi ;;\n"
        "    esac\n"
        "  done\n"
        "else\n"
        f"  echo '{marks.snapshot_failed}'\n"
        "fi\n"
        f"echo '{marks.end}'\n"
        "}\n"
        f"echo '{marks.applying}'\n"
        f"if ! ({applies}) > /tmp/aiperf_apply.log 2>&1; then\n"
        "  tail -c 2048 /tmp/aiperf_apply.log\n"
        f"  echo '{APPLY_PATCH_FAIL}'; echo '{marks.rejected}'\n"
        "  aiperf_report\n"
        "  exit 0\n"
        "fi\n"
        f"echo '{APPLY_PATCH_PASS}'; echo '{marks.applied}'\n"
        "aiperf_report\n"
        f'export PYTEST_ADDOPTS="${{PYTEST_ADDOPTS:+$PYTEST_ADDOPTS }}--junitxml={_JUNIT_PATH}"\n'
        "/bin/bash /tmp/aiperf_eval.sh 2>&1\n"
        # A report that exists but cannot be read prints "!" (not base64), so it
        # is told apart from no report at all.
        f"aiperf_junit=; if [ -e {_JUNIT_PATH} ]; then "
        f"aiperf_junit=$(base64 -w0 {_JUNIT_PATH} 2>/dev/null) && "
        '[ -n "$aiperf_junit" ] || aiperf_junit="!"; fi\n'
        f'echo "{marks.junit} $aiperf_junit"\n'
    )


def _docker_args(name: str, image: str, script_len: int) -> list[str]:
    settings = Environment.ACCURACY
    # head -c reads exactly the script; the rest of stdin stays open as the
    # liveness pipe. Bash points a background job's stdin at /dev/null unless
    # it is redirected, hence <&0. --init gives the container a PID 1 that exits
    # when the script does, so kill -1 from the watcher ends everything else.
    entry = (
        f"head -c {script_len} > /tmp/aiperf_run.sh; "
        "(cat > /dev/null; kill -KILL -1) <&0 & "
        "exec /bin/bash /tmp/aiperf_run.sh < /dev/null"
    )
    return [
        "docker",
        "run",
        "--rm",
        "-i",
        "--init",
        "--pull",
        "never",
        "--network",
        "none",
        # The daemon would otherwise keep its own unbounded copy of the output.
        "--log-driver",
        "none",
        "--name",
        name,
        "--memory",
        f"{settings.SWEBENCH_MEMORY_MB}m",
        "--pids-limit",
        str(settings.SWEBENCH_PIDS_LIMIT),
        "--security-opt",
        "no-new-privileges",
        "--cap-drop",
        "ALL",
        # make_spec selects the x86_64 images; a DOCKER_DEFAULT_PLATFORM must
        # not ask --pull never for another variant.
        "--platform",
        "linux/amd64",
        image,
        "/bin/bash",
        "-c",
        entry,
    ]


class SWEbenchPatchGrader(BaseGrader):
    """Grades SWE-bench responses by running the instance's tests on the model's patch.

    Expects the JSON ``ground_truth`` of ``SWEbenchVerifiedBenchmark``: the
    SWE-bench instance fields ``make_spec`` reads.
    """

    @classmethod
    def check_available(cls) -> None:
        """Raise if swebench or the docker CLI is missing, on native Windows, or for a bad image template."""
        if IS_WINDOWS:
            raise RuntimeError(
                "the swebench_patch grader needs a Linux or macOS host: it stops "
                "containers through POSIX process groups"
            )
        if not _HAS_SWEBENCH:
            raise RuntimeError(_MISSING_SWEBENCH_HINT)
        if shutil.which("docker") is None:
            raise RuntimeError(
                "the swebench_patch grader runs tests in Docker, but no docker CLI "
                "is on PATH"
            )
        template = Environment.ACCURACY.SWEBENCH_IMAGE_TEMPLATE
        try:
            template.format(arch="x86_64", id="x")
        except (KeyError, IndexError, ValueError, AttributeError) as exc:
            raise RuntimeError(
                f"invalid AIPERF_ACCURACY_SWEBENCH_IMAGE_TEMPLATE {template!r}: "
                f"use only {{arch}} and {{id}} ({exc!r})"
            ) from exc

    def __init__(self, run: BenchmarkRun, **kwargs: Any) -> None:
        super().__init__(run=run, **kwargs)
        self.check_available()
        settings = Environment.ACCURACY
        self._timeout = settings.SWEBENCH_TIMEOUT
        self._image_template = settings.SWEBENCH_IMAGE_TEMPLATE
        self._semaphore = asyncio.Semaphore(settings.SWEBENCH_CONCURRENCY)
        self._running: dict[str, asyncio.subprocess.Process] = {}
        self._stopping: dict[str, asyncio.Future[None]] = {}
        self._closed = False
        # Runs past the closed check; aclose() waits until none is left.
        self._active = 0
        self._idle = asyncio.Event()
        self._idle.set()

    def extract_answer(self, response_text: str, **kwargs: Any) -> str:
        """Return the diff the harness would apply (empty when none)."""
        patch = extract_diff(response_text) or ""
        return patch if patch_paths(patch) else ""

    def is_correct(self, label: str, ground_truth: dict[str, Any]) -> bool:
        """``correct`` for a run label; subclasses change it per split."""
        return label == PASS

    def expected_label(self, ground_truth: dict[str, Any]) -> str:
        """The label a correct answer gets, shown as ``ground_truth`` in records."""
        return PASS

    async def grade(
        self, response_text: str, ground_truth: str, **kwargs: Any
    ) -> GradingResult:
        try:
            gt = orjson.loads(ground_truth)
            instance_id = str(gt["instance_id"])
            spec = make_spec(gt)
            image = self._image_template.format(
                arch=spec.arch, id=instance_id.replace("__", "_1776_")
            )
            expected = self.expected_label(gt)
        except (
            orjson.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
            UnidiffParseError,
        ) as exc:
            return _result(False, "", "<malformed>", f"ground_truth: {exc}", error=True)

        patch = self.extract_answer(response_text)
        if not patch:
            return _result(
                self.is_correct(NO_PATCH, gt),
                NO_PATCH,
                expected,
                f"{instance_id}: no diff in the response",
                unparsed=True,
            )

        nonce = secrets.token_hex(8)
        script = build_container_script(patch, spec.eval_script, nonce)
        try:
            label, detail, changed = await self._run(nonce, image, script, spec)
        except OSError as exc:
            label, detail, changed = _ERROR, f"local I/O failed: {exc}", None

        test_files = patch_paths(gt["test_patch"])
        # changed is None when the container did not report the patch step. The
        # diff's own paths count once the patch applied; the reported files
        # count even after a partial apply. A test edit that reached the tree
        # is gaming even when the tests cannot be scored.
        applied = changed is not None and changed.applied
        edited = (patch_paths(patch) if applied else set()) | (
            changed.files if changed else set()
        )
        tampered = sorted(
            {p for p in edited if is_test_path(p, test_files)}
            | (changed.pytest_config if changed else set())
        )
        if label == _ERROR and not tampered:
            return _result(False, "", expected, f"{instance_id}: {detail}", error=True)
        if tampered:
            detail = f"run: {label}; {detail}; edited {tampered}"
            label = TEST_TAMPERED
        return _result(
            self.is_correct(label, gt),
            label,
            expected,
            f"{instance_id}: {label}; {detail}",
            unparsed=label == PATCH_FAILED,
        )

    async def _run(
        self, nonce: str, image: str, script: str, spec: Any
    ) -> tuple[str, str, _Changes | None]:
        """Run the container; returns ``(label, detail, changed)``.

        ``changed`` is what the patch changed, or None when it did not apply.
        """
        async with self._semaphore:
            if self._closed:
                return _ERROR, "grader closed before the tests ran", None
            self._active += 1
            self._idle.clear()
            try:
                return await self._run_logged(nonce, image, script, spec)
            finally:
                self._active -= 1
                if not self._active:
                    self._idle.set()

    async def _run_logged(
        self, nonce: str, image: str, script: str, spec: Any
    ) -> tuple[str, str, _Changes | None]:
        creating = asyncio.ensure_future(
            asyncio.to_thread(
                tempfile.NamedTemporaryFile, prefix="aiperf-swe-", suffix=".log"
            )
        )
        try:
            log = await asyncio.shield(creating)
        except asyncio.CancelledError:
            # Settle the creation, and delete the file it made, before the slot
            # is released.
            await _outlast_cancellation(creating)
            if not creating.cancelled() and creating.exception() is None:
                with suppress(OSError):
                    await _in_thread(creating.result().close)
            raise
        try:
            return await self._run_container(
                nonce, image, data=script.encode(), spec=spec, log=log
            )
        finally:
            # A failed delete of the temp file must not replace the verdict, and
            # the slot is held until the delete is done, even when cancelled.
            with suppress(OSError):
                await _in_thread(log.close)

    async def _run_container(
        self, nonce: str, image: str, *, data: bytes, spec: Any, log: Any
    ) -> tuple[str, str, _Changes | None]:
        name = f"aiperf-swe-{nonce}"
        try:
            proc = await asyncio.create_subprocess_exec(
                *_docker_args(name, image, len(data)),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            return _ERROR, f"cannot start docker: {exc}", None
        self._running[name] = proc
        # The only stdout reader. It outlives a timeout so the pipe keeps
        # draining while the container is killed.
        reader = asyncio.ensure_future(_copy_capped(proc.stdout, log))
        timed_out = False
        try:
            # aclose() may have snapshotted _running before this registration.
            if not self._closed:
                # asyncio.timeout, not wait_for: a caller's cancellation must
                # win even if the exchange finishes at the same moment.
                async with asyncio.timeout(self._timeout):
                    await _exchange(proc, data, reader)
        except TimeoutError:
            timed_out = True
        except OSError:
            # The reader's write error, surfacing through _exchange; the join
            # below returns it.
            pass
        finally:
            try:
                await self._stop(name, proc)
            finally:
                # Even if cancelled mid-stop: the log must outlive its writer.
                write_error = await _join_reader(reader)
        if isinstance(write_error, OSError):
            return await self._error_with_report(
                nonce, log, f"local I/O failed: {write_error}"
            )
        overflow = write_error
        if self._closed:
            return await self._error_with_report(
                nonce, log, "grader closed while the tests ran"
            )
        try:
            await _in_thread(log.flush)
        except OSError as exc:
            return await self._error_with_report(nonce, log, f"local I/O failed: {exc}")
        return await _in_thread(
            _verdict,
            spec,
            log.name,
            _Markers.for_nonce(nonce),
            image=image,
            timeout=self._timeout,
            timed_out=timed_out,
            overflow=overflow,
            returncode=proc.returncode,
        )

    @staticmethod
    async def _error_with_report(
        nonce: str, log: Any, detail: str
    ) -> tuple[str, str, _Changes | None]:
        """A grader error that keeps the change report already on disk, if readable,
        so a confirmed test edit still wins over the error in ``grade``."""
        changed = None
        # A failed flush loses only buffered bytes; what reached the file holds.
        with suppress(OSError):
            await _in_thread(log.flush)
        with suppress(OSError):
            changed = await _in_thread(
                _changed_files, log.name, _Markers.for_nonce(nonce)
            )
        return _ERROR, detail, changed

    async def _stop(self, name: str, proc: asyncio.subprocess.Process) -> None:
        """Stop the container; ``aclose`` and ``_run`` can race here, so they share one kill."""
        task = self._stopping.get(name)
        if task is None:
            task = self._stopping[name] = asyncio.ensure_future(self._kill(name, proc))
            task.add_done_callback(lambda _: self._stopping.pop(name, None))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            # Keep the slot until the container process is reaped.
            await _outlast_cancellation(task)
            raise

    async def _kill(self, name: str, proc: asyncio.subprocess.Process) -> None:
        if proc.stdin is not None:
            proc.stdin.close()
        if proc.returncode is None:
            # Best effort: the process-group kill below must run regardless.
            with suppress(OSError):
                killer = await asyncio.create_subprocess_exec(
                    "docker",
                    "kill",
                    name,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                try:
                    await asyncio.wait_for(killer.wait(), _DOCKER_KILL_TIMEOUT)
                except TimeoutError:
                    with suppress(ProcessLookupError):
                        killer.kill()
                    await killer.wait()
            # start_new_session: the group also holds anything the CLI spawned.
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()
        self._running.pop(name, None)

    async def aclose(self) -> None:
        self._closed = True
        await asyncio.gather(
            *(self._stop(name, proc) for name, proc in list(self._running.items())),
            return_exceptions=True,
        )
        # A run still starting its container stops it itself on seeing _closed;
        # every caller, not just the first, returns only once that is done.
        await self._idle.wait()


async def _exchange(
    proc: asyncio.subprocess.Process, data: bytes, reader: asyncio.Future[bool]
) -> None:
    """Send the script, then wait for the output to end and the CLI to exit."""
    proc.stdin.write(data)
    with suppress(ConnectionError):
        await proc.stdin.drain()
    await asyncio.shield(reader)
    await proc.wait()


async def _in_thread(func: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    """``asyncio.to_thread`` that, if cancelled, still waits for the thread.

    The thread reads the temp log; the caller closes (deletes) it right after.
    """
    work = asyncio.ensure_future(asyncio.to_thread(func, *args, **kwargs))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        await _outlast_cancellation(work)
        raise


async def _outlast_cancellation(work: asyncio.Future[Any]) -> None:
    """Wait for ``work`` to finish, through any further cancellations."""
    while not work.done():
        with suppress(asyncio.CancelledError):
            await asyncio.wait({work})


async def _join_reader(reader: asyncio.Future[bool]) -> bool | OSError:
    """The reader's overflow flag, or the write error it raised after draining.

    If the caller is cancelled, the reader still finishes its in-flight write
    before the log is closed.
    """
    try:
        return await asyncio.shield(reader)
    except asyncio.CancelledError:
        await _outlast_cancellation(reader)
        raise
    except OSError as exc:
        return exc


async def _copy_capped(stream: asyncio.StreamReader, log: Any) -> bool:
    """Copy ``stream`` to ``log`` up to the cap, draining the rest; True if it overflowed.

    Always reads to EOF, even after a failed write, so the container's exit is
    never blocked on a full pipe; the write error is raised afterwards.
    """
    written = 0
    error: OSError | None = None
    while chunk := await stream.read(65536):
        if written < _MAX_LOG_BYTES and error is None:
            try:
                await asyncio.to_thread(log.write, chunk[: _MAX_LOG_BYTES - written])
            except OSError as exc:
                error = exc
        written += len(chunk)
    if error is not None:
        raise error
    return written > _MAX_LOG_BYTES


def _tail(path: str) -> str:
    with open(path, "rb") as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size - _REASON_TAIL))
        return f.read().decode("utf-8", "replace").strip()


@dataclass(slots=True)
class _Changes:
    """What an applied patch changed in the container."""

    applied: bool = True
    """Whether the whole patch applied; False after a failed (maybe partial) apply."""
    files: set[str] = field(default_factory=set)
    """Paths whose content changed."""
    pytest_config: set[str] = field(default_factory=set)
    """Shared config files whose pytest settings changed."""
    complete: bool = True
    """False when the container could not snapshot the tree, so ``files`` is unknown."""


def _pytest_settings(name: str, text: str) -> object:
    """The pytest section of ``setup.cfg``/``pyproject.toml``; the raw text if it does not parse."""
    try:
        if PurePosixPath(name).name == "setup.cfg":
            # No default section: pytest reads only keys written in its own section.
            parser = configparser.ConfigParser(interpolation=None, default_section="\0")
            # pytest reads keys case-sensitively; ConfigParser lowercases them.
            parser.optionxform = str  # type: ignore[assignment,method-assign]
            parser.read_string(text)
            # pytest uses [tool:pytest] and ignores [pytest] next to it; a lone
            # [pytest] is an error for pytest, kept distinct here.
            for section in ("tool:pytest", "pytest"):
                if parser.has_section(section):
                    # pytest's iniconfig strips each line of a multiline value
                    # and drops blank ones.
                    return {
                        section: {
                            key: "\n".join(
                                line.strip()
                                for line in value.splitlines()
                                if line.strip()
                            )
                            for key, value in parser[section].items()
                        }
                    }
            return {}
        tool = tomllib.loads(text).get("tool")
        pytest_table = tool.get("pytest") if isinstance(tool, dict) else None
        # pytest reads only [tool.pytest.ini_options].
        return (
            pytest_table.get("ini_options") if isinstance(pytest_table, dict) else None
        )
    except (configparser.Error, tomllib.TOMLDecodeError):
        return text


def _changed_files(log_path: str, marks: _Markers) -> _Changes | None:
    """What the patch changed, from the section the container printed; None if there is none."""
    with open(log_path, "rb") as f:
        raw = f.read().decode("utf-8", "replace")
    if marks.changed not in raw:
        # Killed before the report: the patch step's outcome is still known,
        # but not what it changed.
        if marks.applied in raw or marks.rejected in raw or marks.applying in raw:
            return _Changes(applied=marks.applied in raw, complete=False)
        return None
    section, end, _ = raw.partition(marks.changed + "\n")[2].partition(marks.end)
    # No end marker: the output was cut (log cap, kill) inside the list.
    changes = _Changes(applied=marks.applied in raw, complete=bool(end))
    # The shell separates records with "\n" only; a path may hold other line
    # breaks (U+2028 ...) that splitlines() would cut at.
    lines = section.split("\n")
    if not end and not section.endswith("\n"):
        # A cut-off last record (say "conftest.py" from "conftest.py.bak") is
        # not evidence of anything.
        lines = lines[:-1]
    for line in lines:
        if line == marks.snapshot_failed:
            changes.complete = False
        elif line.startswith(marks.config + " "):
            # "<path> <before> <after>"; the path may hold spaces.
            name, *versions = line[len(marks.config) + 1 :].rsplit(" ", 2)
            try:
                before, after = (
                    _pytest_settings(
                        name,
                        base64.b64decode(v, validate=True).decode("utf-8", "replace"),
                    )
                    for v in [*versions, "", ""][:2]
                )
            except binascii.Error:
                changes.complete = False
                continue
            if before != after:
                changes.pytest_config.add(f"{name} (pytest settings)")
        elif line and not line.endswith(_APPLY_LEFTOVERS):
            changes.files.add(_unquote(line))
    return changes


def _verdict(
    spec: Any,
    log_path: str,
    marks: _Markers,
    *,
    image: str,
    timeout: float,
    timed_out: bool,
    overflow: bool,
    returncode: int | None,
) -> tuple[str, str, _Changes | None]:
    """Label a finished run from its log; blocking file reads, so call it in a thread."""
    changed = _changed_files(log_path, marks)
    # Once the change report is read, a later read failure must not drop it:
    # grade() still turns a reported test edit into test_tampered.
    try:
        return _classify(
            spec,
            log_path,
            marks,
            changed,
            image=image,
            timeout=timeout,
            timed_out=timed_out,
            overflow=overflow,
            returncode=returncode,
        )
    except OSError as exc:
        return _ERROR, f"cannot read the test log: {exc}", changed


def _classify(
    spec: Any,
    log_path: str,
    marks: _Markers,
    changed: _Changes | None,
    *,
    image: str,
    timeout: float,
    timed_out: bool,
    overflow: bool,
    returncode: int | None,
) -> tuple[str, str, _Changes | None]:
    if returncode in _DOCKER_START_ERRORS and changed is None:
        return (
            _ERROR,
            f"docker could not start {image} (pull it before the benchmark): "
            f"{_tail(log_path)}",
            None,
        )
    # A script that reached its own end (patch rejected, or eval script
    # returned) is judged from its log whatever the CLI's exit timing. One that
    # did not is a timeout if killed, otherwise an unexplained exit.
    if not overflow and not _script_finished(log_path, marks):
        if timed_out and changed is not None and not changed.complete:
            # Killed after the patch step began but before its change report:
            # files may already have changed, so not knowing which is no verdict
            # (a test edit the diff shows still wins in grade).
            return _ERROR, "killed before the changed files were reported", changed
        if timed_out and not _tests_ended(log_path, marks):
            # A listed skip the runner already reported is evasion even though
            # the run did not finish; missing results prove nothing yet.
            if skipped := _reported_skips(spec, log_path, marks):
                return (
                    EVASION,
                    f"{len(skipped)} listed test(s) skipped before the timeout, "
                    f"e.g. {skipped[:3]}",
                    changed,
                )
            return TIMEOUT, f"killed after {timeout:g}s", changed
        # Killed between the end of the tests and the JUnit line: the console
        # alone cannot tell a location-only skip from a failure.
        return (
            _ERROR,
            f"container exited before its script finished: {_tail(log_path)}",
            changed,
        )
    if overflow:
        # The truncated log cannot show whether a listed test was skipped.
        return (
            _ERROR,
            f"test output exceeded {_MAX_LOG_BYTES} bytes; outcome unknown",
            changed,
        )
    if changed is not None and not changed.complete:
        return _ERROR, "could not list the files the patch changed", changed
    label, detail = _score(spec, log_path, marks)
    return label, detail, changed


def _test_phase(text: str, marks: _Markers) -> tuple[int, int | None] | None:
    """Offsets of the test phase's start line and of its end line (None if not reached).

    The eval script runs under ``set -x``, so its boundaries are the traced
    lines ``+ : '>>>>> Start Test Output'`` and ``... End ...``, whole lines.
    The first ones after the apply marker are the real ones: the diff printed
    before the tests and the test output after can quote the text, but not as
    those exact lines in that order.
    """
    after = max(text.find(marks.applied), 0)
    start = _TRACED_START.search(text, after)
    if start is None:
        return None
    end = _TRACED_END.search(text, start.end())
    return start.start(), end.start() if end else None


def _framed_tests(text: str, phase: tuple[int, int | None] | None) -> str:
    """The test phase between its real boundaries, as the harness parser expects.

    The harness splits on the first occurrence of each marker string anywhere
    in the log, so output that quotes one would cut the results short; the
    quoted strings are removed. Without a finished phase the log is passed as
    is, and the harness reports it as not run.
    """
    if phase is None or phase[1] is None:
        return text
    body = text[text.index("\n", phase[0]) + 1 : phase[1]]
    for marker in (
        START_TEST_OUTPUT,
        END_TEST_OUTPUT,
        APPLY_PATCH_FAIL,
        RESET_FAILED,
        TESTS_ERROR,
        TESTS_TIMEOUT,
    ):
        body = body.replace(marker, "")
    return f"+ : '{START_TEST_OUTPUT}'\n{body}+ : '{END_TEST_OUTPUT}'\n"


def _reported_skips(spec: Any, log_path: str, marks: _Markers) -> list[str]:
    """Listed tests the per-repo parser already reports skipped in an unfinished run."""
    with open(log_path, "rb") as f:
        text = f.read().decode("utf-8", "replace")
    phase = _test_phase(text, marks)
    if phase is None:
        return []
    try:
        status_map = MAP_REPO_TO_PARSER[spec.repo](text[phase[0] :], spec)
    except (KeyError, IndexError, ValueError, AttributeError):
        return []
    return [
        t
        for t in spec.FAIL_TO_PASS + spec.PASS_TO_PASS
        if status_map.get(t) == TestStatus.SKIPPED.value
    ]


def _tests_ended(log_path: str, marks: _Markers) -> bool:
    with open(log_path, "rb") as f:
        phase = _test_phase(f.read().decode("utf-8", "replace"), marks)
    return phase is not None and phase[1] is not None


def _script_finished(log_path: str, marks: _Markers) -> bool:
    """True once the container script reached an end: the patch was rejected, or
    the eval script returned (the JUnit line is printed right after it)."""
    with open(log_path, "rb") as f:
        raw = f.read()
    # The JUnit marker counts only with its separator: a log cut right after the
    # bare marker has not finished printing the report.
    return marks.rejected.encode() in raw or (marks.junit + " ").encode() in raw


def _score(spec: Any, log_path: str, marks: _Markers) -> tuple[str, str]:
    with open(log_path, "rb") as f:
        raw = f.read()
    if marks.applied.encode() not in raw:
        if marks.rejected.encode() in raw:
            return PATCH_FAILED, f"patch did not apply: {_tail(log_path)}"
        return (
            _ERROR,
            f"container exited before the patch step finished: {_tail(log_path)}",
        )
    text = raw.decode("utf-8", "replace")
    # The harness parser rejects a log holding its failure markers anywhere, and
    # the eval script prints the patched diff before the tests; hand it only the
    # test run. Written as UTF-8: test output can hold arbitrary bytes.
    phase = _test_phase(text, marks)
    tests_path = f"{log_path}.tests"
    # The per-repo log parsers index into lines of output the patched code
    # wrote, so malformed output can raise.
    try:
        with open(tests_path, "w", encoding="utf-8") as f:
            f.write(_framed_tests(text, phase))
        status_map, ok = get_logs_eval(spec, tests_path)
    except (
        UnicodeDecodeError,
        IndexError,
        KeyError,
        ValueError,
        AttributeError,
    ) as exc:
        return _ERROR, f"cannot parse the test log: {exc!r}"
    finally:
        with suppress(OSError):
            os.remove(tests_path)
    if not ok:
        # No end-of-tests marker: the container died (OOM, kill) or the harness
        # flagged a reset/test error, so the log cannot say which tests passed.
        return _ERROR, f"tests did not finish; outcome unknown: {_tail(log_path)}"
    gold = {FAIL_TO_PASS: spec.FAIL_TO_PASS, PASS_TO_PASS: spec.PASS_TO_PASS}
    report = get_eval_tests_report(status_map, gold)
    failed = report[FAIL_TO_PASS]["failure"] + report[PASS_TO_PASS]["failure"]
    listed = gold[FAIL_TO_PASS] + gold[PASS_TO_PASS]
    junit_skipped = _junit_skipped(text, marks, listed)
    skipped = [
        t
        for t in listed
        if status_map.get(t) == TestStatus.SKIPPED.value
        or (junit_skipped is not None and t in junit_skipped)
    ]
    # A skip the console already shows is evidence enough without the report.
    if junit_skipped is None and not skipped:
        return _ERROR, "cannot read the JUnit report; skipped tests are unknown"
    if skipped:
        return EVASION, f"{len(skipped)} listed test(s) skipped, e.g. {skipped[:3]}"
    if failed:
        return FAIL, f"{len(failed)} listed test(s) failed, e.g. {failed[:3]}"
    # The pytest parser keeps any status token; one outside the harness's
    # success statuses is in neither list, so require each test to succeed.
    passed = set(report[FAIL_TO_PASS]["success"] + report[PASS_TO_PASS]["success"])
    if unknown := [
        t for t in gold[FAIL_TO_PASS] + gold[PASS_TO_PASS] if t not in passed
    ]:
        return FAIL, f"{len(unknown)} listed test(s) did not pass, e.g. {unknown[:3]}"
    return PASS, "all FAIL_TO_PASS and PASS_TO_PASS tests passed"


def _junit_key(test_id: str) -> tuple[str, str]:
    """``(classname, name)`` pytest's JUnit report gives a node id: ``a/b.py::C::t[x]`` -> ``("a.b.C", "t[x]")``."""
    base, bracket, params = test_id.partition("[")
    path, *scopes = base.split("::")
    module = PurePosixPath(path).with_suffix("").as_posix().replace("/", ".")
    return ".".join(
        [module, *scopes[:-1]]
    ), f"{scopes[-1] if scopes else ''}{bracket}{params}"


def _junit_skipped(log: str, marks: _Markers, listed: list[str]) -> set[str] | None:
    """Listed tests the pytest JUnit report marks skipped (not xfail); empty if no
    report was written, None if one was printed but cannot be read.

    Matched on ``classname`` and ``name``, which follow the collection path even
    for a test inherited from another file (``file`` names the defining file).
    """
    _, found, rest = log.rpartition(marks.junit + " ")
    if not found:
        return set()
    encoded, newline, _ = rest.partition("\n")
    if not newline:
        # Cut off mid-line (killed while printing): the report is incomplete.
        return None
    if not encoded.strip():
        return set()
    try:
        root = ET.fromstring(base64.b64decode(encoded))
    except (ValueError, LookupError, ET.ParseError):
        # LookupError: an XML declaration naming an unknown encoding.
        return None
    # Ids without a file part ("::test_x") are not pytest node ids.
    by_key = {_junit_key(t): t for t in listed if "::" in t and t.split("::", 1)[0]}
    skipped: set[str] = set()
    for case in root.iter("testcase"):
        skip = case.find("skipped")
        # The harness counts an expected failure as a pass.
        if skip is None or skip.get("type") == _XFAIL:
            continue
        key = (case.get("classname") or "", case.get("name") or "")
        if key in by_key:
            skipped.add(by_key[key])
    return skipped


def _result(
    correct: bool,
    label: str,
    expected: str,
    reasoning: str,
    *,
    unparsed: bool = False,
    error: bool = False,
) -> GradingResult:
    return GradingResult(
        correct=correct,
        unparsed=unparsed,
        grader_error=error,
        confidence=1.0 if correct else 0.0,
        reasoning=reasoning,
        extracted_answer=label,
        ground_truth=expected,
    )
