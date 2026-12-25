# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the private ``grade/v1`` grader process boundary."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import pytest


def _hello(**overrides: Any) -> dict[str, Any]:
    expected: dict[str, Any] = {
        "packages": {
            "sympy": "1.14.0",
            "lighteval": "0.13.0",
            "latex2sympy2-extended": "1.0.6",
            "antlr4-python3-runtime": "4.13.2",
        },
        "python_minor": [f"{sys.version_info.major}.{sys.version_info.minor}"],
        "implementation": "cpython",
    }
    request: dict[str, Any] = {
        "protocol_version": 1,
        "op": "hello",
        "request_id": "r1",
        "expected": expected,
    }
    request.update(overrides)
    return request


def _grade(**overrides: Any) -> dict[str, Any]:
    request: dict[str, Any] = {
        "protocol_version": 1,
        "op": "grade",
        "request_id": "r2",
        "grader": "exact_match",
        "items": [{"index": 0, "response": "a", "ground_truth": "a"}],
    }
    request.update(overrides)
    return request


def test_decoder_rejects_duplicate_keys() -> None:
    from aiperf.grader_shim import GraderProtocolError, _decode_frame

    with pytest.raises(GraderProtocolError, match="duplicate"):
        _decode_frame(b'{"protocol_version":1,"protocol_version":2}')


def test_decoder_rejects_non_finite_numbers() -> None:
    from aiperf.grader_shim import GraderProtocolError, _decode_frame

    with pytest.raises(GraderProtocolError, match="non-finite"):
        _decode_frame(b'{"protocol_version":1,"x":NaN}')


def test_decoder_rejects_non_utf8_and_non_object() -> None:
    from aiperf.grader_shim import GraderProtocolError, _decode_frame

    with pytest.raises(GraderProtocolError, match="not UTF-8"):
        _decode_frame(b"\xff\xfe")
    with pytest.raises(GraderProtocolError, match="one JSON object"):
        _decode_frame(b"[1,2]")


def test_decoder_rejects_malformed_json() -> None:
    from aiperf.grader_shim import GraderProtocolError, _decode_frame

    with pytest.raises(GraderProtocolError, match="not valid JSON"):
        _decode_frame(b"{not json")


def test_hello_rejects_unsupported_protocol_version() -> None:
    from aiperf.grader_shim import GraderProtocolError, GraderSession

    with pytest.raises(GraderProtocolError) as captured:
        GraderSession().handle(_hello(protocol_version=99))
    assert captured.value.code == "unsupported_version"


def test_hello_rejects_unknown_fields() -> None:
    from aiperf.grader_shim import GraderProtocolError, GraderSession

    with pytest.raises(GraderProtocolError, match="unknown"):
        GraderSession().handle(_hello(extra=True))


def test_hello_rejects_wrong_interpreter_implementation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aiperf import grader_shim

    monkeypatch.setattr(grader_shim, "_python_implementation", lambda: "pypy")
    with pytest.raises(grader_shim.GraderProtocolError) as captured:
        grader_shim.GraderSession().handle(_hello())
    assert captured.value.code == "unsupported_version"


def test_hello_rejects_unsupported_python_minor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aiperf import grader_shim

    monkeypatch.setattr(grader_shim, "_python_minor", lambda: "2.7")
    with pytest.raises(grader_shim.GraderProtocolError) as captured:
        grader_shim.GraderSession().handle(_hello())
    assert captured.value.code == "unsupported_version"


def test_hello_reports_pin_mismatch_for_missing_packages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing pinned distribution is a pin_mismatch.

    Deterministic in both environments: the lookup is patched to miss, so the
    test holds whether or not the ambient interpreter carries the extra.
    """
    from aiperf import grader_shim

    monkeypatch.setattr(grader_shim, "_package_version", lambda name: None)
    with pytest.raises(grader_shim.GraderProtocolError) as captured:
        grader_shim.GraderSession().handle(_hello())
    assert captured.value.code == "pin_mismatch"
    assert "sympy is not installed" in captured.value.message


def test_hello_reports_pin_mismatch_for_wrong_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aiperf import grader_shim

    monkeypatch.setattr(grader_shim, "_package_version", lambda name: "0.0.0")
    with pytest.raises(grader_shim.GraderProtocolError) as captured:
        grader_shim.GraderSession().handle(_hello())
    assert captured.value.code == "pin_mismatch"
    assert "expected 1.14.0" in captured.value.message


def test_hello_refuses_degraded_mode_with_hidden_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All pins satisfied but an optional import flag false -> degraded_mode."""
    from aiperf import grader_shim

    pins = {
        "sympy": "1.14.0",
        "lighteval": "0.13.0",
        "latex2sympy2-extended": "1.0.6",
        "antlr4-python3-runtime": "4.13.2",
    }
    monkeypatch.setattr(grader_shim, "_package_version", lambda name: pins.get(name))
    pytest.importorskip("aiperf.accuracy.graders.math")
    import aiperf.accuracy.graders.lighteval_grader as lighteval_grader
    import aiperf.accuracy.graders.math as math_grader

    # The base test environment lacks sympy/lighteval, so the flags are
    # already false; force them true first to prove the shim re-reads them.
    monkeypatch.setattr(math_grader, "_HAS_SYMPY", False)
    monkeypatch.setattr(math_grader, "_HAS_LATEX2SYMPY", True)
    monkeypatch.setattr(lighteval_grader, "_HAS_LIGHTEVAL", True)
    with pytest.raises(grader_shim.GraderProtocolError) as captured:
        grader_shim.GraderSession().handle(_hello())
    assert captured.value.code == "degraded_mode"
    assert "math._HAS_SYMPY" in captured.value.message


def test_pure_regex_grader_hello_needs_no_optional_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grader that uses none of the extra starts on a bare install.

    The expected package set is empty, so neither the pin gate nor the
    degraded-mode import check fires even when every optional dependency is
    absent. This is the plain-wheel ``mmlu``/``mmlu_pro``/``gsm8k`` journey.
    """
    from aiperf import grader_shim

    pytest.importorskip("aiperf.accuracy.graders.math")
    import aiperf.accuracy.graders.lighteval_grader as lighteval_grader
    import aiperf.accuracy.graders.math as math_grader

    # Force every optional-import flag false so this proves the empty pin set
    # skips the degraded-mode check, whatever the test environment installs.
    monkeypatch.setattr(math_grader, "_HAS_SYMPY", False)
    monkeypatch.setattr(math_grader, "_HAS_LATEX2SYMPY", False)
    monkeypatch.setattr(lighteval_grader, "_HAS_LIGHTEVAL", False)
    monkeypatch.setattr(grader_shim, "_package_version", lambda name: None)
    request = _hello()
    request["expected"]["packages"] = {}
    response = grader_shim.GraderSession().handle(request)
    assert response["op"] == "ready"
    assert response["identity"]["packages"] == {}
    assert response["identity"]["reference_environment"] is False


def test_math_grader_hello_does_not_require_lighteval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``math`` needs the SymPy/LaTeX stack only, never Lighteval."""
    from aiperf import grader_shim

    pytest.importorskip("aiperf.accuracy.graders.math")
    import aiperf.accuracy.graders.lighteval_grader as lighteval_grader
    import aiperf.accuracy.graders.math as math_grader

    pins = {
        "sympy": "1.14.0",
        "latex2sympy2-extended": "1.0.6",
        "antlr4-python3-runtime": "4.13.2",
    }
    monkeypatch.setattr(grader_shim, "_package_version", lambda name: pins.get(name))
    monkeypatch.setattr(math_grader, "_HAS_SYMPY", True)
    monkeypatch.setattr(math_grader, "_HAS_LATEX2SYMPY", True)
    monkeypatch.setattr(lighteval_grader, "_HAS_LIGHTEVAL", False)
    request = _hello()
    request["expected"]["packages"] = dict(pins)
    response = grader_shim.GraderSession().handle(request)
    assert response["op"] == "ready"
    assert "lighteval" not in response["identity"]["packages"]
    assert response["identity"]["reference_environment"] is False


def test_grade_before_hello_is_refused() -> None:
    from aiperf.grader_shim import GraderProtocolError, GraderSession

    with pytest.raises(GraderProtocolError, match="hello must be the first"):
        GraderSession().handle(_grade())


def test_unknown_grader_is_refused() -> None:
    from aiperf.grader_shim import GraderProtocolError, GraderSession

    session = GraderSession()
    session._ready = True
    with pytest.raises(GraderProtocolError) as captured:
        session.handle(_grade(grader="code_execution"))
    assert captured.value.code == "unknown_grader"


def test_grade_item_validation() -> None:
    from aiperf.grader_shim import GraderProtocolError, GraderSession

    session = GraderSession()
    session._ready = True
    with pytest.raises(GraderProtocolError, match="1..=64"):
        session.handle(_grade(items=[]))
    with pytest.raises(GraderProtocolError, match="1..=64"):
        session.handle(
            _grade(
                items=[
                    {"index": i, "response": "a", "ground_truth": "a"}
                    for i in range(65)
                ]
            )
        )
    with pytest.raises(GraderProtocolError, match="duplicated"):
        session.handle(
            _grade(
                items=[
                    {"index": 0, "response": "a", "ground_truth": "a"},
                    {"index": 0, "response": "b", "ground_truth": "b"},
                ]
            )
        )
    with pytest.raises(GraderProtocolError, match="integer"):
        session.handle(
            _grade(items=[{"index": True, "response": "a", "ground_truth": "a"}])
        )
    with pytest.raises(GraderProtocolError, match="out of range"):
        session.handle(
            _grade(items=[{"index": 2**31, "response": "a", "ground_truth": "a"}])
        )
    with pytest.raises(GraderProtocolError, match="strings"):
        session.handle(
            _grade(items=[{"index": 0, "response": None, "ground_truth": "a"}])
        )
    with pytest.raises(GraderProtocolError, match="unknown"):
        session.handle(
            _grade(
                items=[
                    {
                        "index": 0,
                        "response": "a",
                        "ground_truth": "a",
                        "extra": 1,
                    }
                ]
            )
        )


def test_shutdown_acknowledged_and_terminal() -> None:
    from aiperf.grader_shim import GraderProtocolError, GraderSession

    session = GraderSession()
    session._ready = True
    response = session.handle(
        {"protocol_version": 1, "op": "shutdown", "request_id": "r9"}
    )
    assert response == {
        "protocol_version": 1,
        "op": "acknowledged",
        "request_id": "r9",
    }
    with pytest.raises(GraderProtocolError, match="terminal"):
        session.handle(_grade())


def test_bounded_error_message_truncates_on_code_point_boundary() -> None:
    from aiperf.grader_shim import MAX_ERROR_MESSAGE_BYTES, _bounded_error_message

    message = "x" * (MAX_ERROR_MESSAGE_BYTES - 1) + "é" * 100
    bounded = _bounded_error_message(message)
    assert len(bounded.encode("utf-8")) <= MAX_ERROR_MESSAGE_BYTES
    short = _bounded_error_message("unchanged")
    assert short == "unchanged"


def test_graded_entry_rejects_out_of_range_confidence() -> None:
    from types import SimpleNamespace

    from aiperf.grader_shim import GraderProtocolError, _graded_entry

    with pytest.raises(GraderProtocolError) as captured:
        _graded_entry(0, SimpleNamespace(confidence=1.5), 1.0)
    assert captured.value.code == "unencodable_result"
    with pytest.raises(GraderProtocolError):
        _graded_entry(0, SimpleNamespace(confidence=float("nan")), 1.0)


def test_grader_source_digest_is_stable() -> None:
    from aiperf.grader_shim import _grader_source_digest

    assert _grader_source_digest() == _grader_source_digest()


@pytest.fixture
def path_only_source_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, bytes], list[Path]]:
    """Exercise the Windows traversal branch without claiming Win32 API proof."""
    from aiperf import grader_shim
    from aiperf.rust_shims import accuracy_worker

    sources = {
        "accuracy/graders/a.py": b"# a\r\n",
        "accuracy/graders/nested/b.py": b"# b\n",
        "accuracy/models.py": b"# models\n",
        "grader_shim.py": b"# shim\n",
    }
    for relative, content in sources.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    active: list[Path] = []

    @contextmanager
    def handle(path: Path, *, directory: bool) -> Iterator[None]:
        # Win32 rejects reparse points and holds every ancestor against writes
        # and deletion. This double verifies routing, types and handle cleanup;
        # the actual Win32 calls need a native Windows runner.
        assert not path.is_symlink()
        assert path.is_dir() if directory else path.is_file()
        if path != path.parent:
            assert path.parent in active
        active.append(path)
        try:
            yield
        finally:
            assert active.pop() == path

    class PathOnlyOS:
        def __getattr__(self, name: str) -> Any:
            return getattr(os, name)

        def open(self, path: Any, flags: int, **kwargs: Any) -> int:
            if kwargs.get("dir_fd") is not None or Path(path).is_dir():
                raise PermissionError("directory descriptors unavailable")
            return os.open(path, flags, **kwargs)

    monkeypatch.setattr(grader_shim, "__file__", str(tmp_path / "grader_shim.py"))
    monkeypatch.setattr(grader_shim, "os", PathOnlyOS())
    monkeypatch.setattr(accuracy_worker, "_SOURCE_DIRECTORY_FDS", False)
    monkeypatch.setattr(accuracy_worker, "_windows_source_handle", handle)
    return tmp_path, sources, active


def test_grader_source_digest_without_directory_descriptors(
    path_only_source_tree: tuple[Path, dict[str, bytes], list[Path]],
) -> None:
    from aiperf.grader_shim import _grader_source_digest

    root, sources, active = path_only_source_tree
    expected = hashlib.sha256()
    for name, content in sources.items():
        encoded = os.fsencode(name)
        expected.update(len(encoded).to_bytes(8, "big"))
        expected.update(encoded)
        expected.update(len(content).to_bytes(8, "big"))
        expected.update(content)
    assert _grader_source_digest() == expected.hexdigest()
    assert active == []
    (root / "accuracy" / "models.py").write_bytes(b"# changed\n")
    assert _grader_source_digest() != expected.hexdigest()
    assert active == []


@pytest.mark.parametrize("failure", ["unsafe_entry", "oversize", "read_error"])
def test_path_only_grader_digest_fails_closed_and_releases_handles(
    path_only_source_tree: tuple[Path, dict[str, bytes], list[Path]],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    from aiperf import grader_shim
    from aiperf.rust_shims import accuracy_worker

    _, _, active = path_only_source_tree
    if failure == "unsafe_entry":
        original = accuracy_worker._windows_source_handle

        @contextmanager
        def refuse(path: Path, *, directory: bool) -> Iterator[None]:
            if path.name == "models.py":
                raise ValueError("reparse point")
            with original(path, directory=directory):
                yield

        monkeypatch.setattr(accuracy_worker, "_windows_source_handle", refuse)
    elif failure == "oversize":
        monkeypatch.setattr(grader_shim, "_MAX_SOURCE_FILE_BYTES", 1)
    else:

        def broken_read(*args: Any) -> bytes:
            raise OSError("private source path must not reach protocol")

        monkeypatch.setattr(grader_shim.os, "read", broken_read, raising=False)
    with pytest.raises(grader_shim.GraderProtocolError) as captured:
        grader_shim._grader_source_digest()
    assert captured.value.code == "internal"
    assert captured.value.message == "grader source identity unavailable"
    assert active == []


def test_lock_digest_is_none_or_hex() -> None:
    from aiperf.grader_shim import _lock_digest

    value = _lock_digest()
    assert value is None or (
        len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def test_reserved_stdout_redirects_ambient_writes() -> None:
    """A process that reserves fd 1 keeps protocol clean and logs ambient output."""
    script = (
        "import sys\n"
        "from aiperf.grader_shim import _reserve_protocol_stdout\n"
        "stream = _reserve_protocol_stdout()\n"
        "print('ambient-write')\n"
        "stream.write(b'protocol-frame\\n')\n"
        "stream.flush()\n"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert completed.stdout == b"protocol-frame\n"
    assert b"ambient-write" in completed.stderr


def test_subprocess_pure_regex_hello_and_shutdown() -> None:
    """An unpinned grader completes the real process handshake on any install."""
    import unicodedata
    from importlib.metadata import PackageNotFoundError, version

    from aiperf.grader_shim import (
        EXPECTED_PACKAGES,
        REFERENCE_PYTHON_MINOR,
        REFERENCE_UNICODE_VERSION,
    )

    installed = {}
    for name in EXPECTED_PACKAGES:
        with suppress(PackageNotFoundError):
            installed[name] = version(name)
    request = _hello()
    request["expected"]["packages"] = {}
    shutdown = {"protocol_version": 1, "op": "shutdown", "request_id": "s"}
    completed = subprocess.run(
        [sys.executable, "-I", "-m", "aiperf.grader_shim"],
        input=b"".join(
            json.dumps(frame).encode() + b"\n" for frame in (request, shutdown)
        ),
        capture_output=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    ready, acknowledged = map(json.loads, completed.stdout.splitlines())
    assert ready["protocol_version"] == 1
    assert ready["op"] == "ready"
    assert ready["request_id"] == "r1"
    assert ready["identity"]["packages"] == installed
    assert ready["identity"]["reference_environment"] is (
        sys.implementation.name == "cpython"
        and f"{sys.version_info.major}.{sys.version_info.minor}"
        == REFERENCE_PYTHON_MINOR
        and unicodedata.unidata_version == REFERENCE_UNICODE_VERSION
        and installed == EXPECTED_PACKAGES
    )
    digest = ready["identity"]["grader_source_sha256"]
    assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
    assert acknowledged == {
        "protocol_version": 1,
        "op": "acknowledged",
        "request_id": "s",
    }


def test_subprocess_hello_fails_closed_without_pins() -> None:
    """The real process boundary: a hello whose expected pins are unmet is
    refused with a bounded error frame.

    Deterministic in both environments: the request expects a sympy version
    no environment carries, so the refusal holds with or without the accuracy
    extra installed (the reference environment has the real pins).
    """
    script = "import sys\nfrom aiperf.grader_shim import main\nmain()\n"
    request = _hello()
    request["expected"]["packages"]["sympy"] = "0.0.0"
    payload = json.dumps(request).encode() + b"\n"
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script],
        input=payload,
        capture_output=True,
        timeout=60,
    )
    line = completed.stdout.splitlines()[0]
    response = json.loads(line)
    assert response["op"] == "error"
    assert response["request_id"] == "r1"
    assert response["code"] == "pin_mismatch"
    assert "sympy" in response["message"]
    assert len(response["message"].encode()) <= 1024


# --- Full-mode tests: require the Python AIPerf grading environment (the accuracy
# extra at its exact pins). They skip in the default unit-test job and run in
# the reference/verification environment.

_FULL_MODE = pytest.mark.skipif(
    not all(
        __import__("importlib.util", fromlist=["util"]).find_spec(name) is not None
        for name in ("sympy", "lighteval", "latex2sympy2_extended")
    ),
    reason="requires the accuracy extra (sympy, lighteval, latex2sympy2-extended)",
)


def _full_hello(session: Any) -> dict[str, Any]:
    response = session.handle(_hello())
    assert response["op"] == "ready"
    return response["identity"]


@_FULL_MODE
def test_full_hello_identity_is_complete_and_closed() -> None:
    from aiperf.grader_shim import (
        BUILD_IDENTITY,
        GRADER_CLASS_PATHS,
        ORACLE_REVISION,
        GraderSession,
    )

    identity = _full_hello(GraderSession())
    assert set(identity) == {
        "build_identity",
        "oracle_revision",
        "grader_source_sha256",
        "python",
        "packages",
        "optional_dependency_mode",
        "graders",
        "hash_seed",
        "lock_sha256",
        "reference_environment",
    }
    assert identity["build_identity"] == BUILD_IDENTITY
    assert identity["oracle_revision"] == ORACLE_REVISION
    assert identity["optional_dependency_mode"] == "full"
    assert identity["graders"] == sorted(GRADER_CLASS_PATHS)
    assert set(identity["python"]) == {"implementation", "version", "unicode_version"}
    assert identity["packages"]["sympy"] == "1.14.0"
    assert identity["packages"]["lighteval"] == "0.13.0"
    assert identity["packages"]["latex2sympy2-extended"] == "1.0.6"
    assert identity["packages"]["antlr4-python3-runtime"] == "4.13.2"
    assert isinstance(identity["reference_environment"], bool)


@_FULL_MODE
@pytest.mark.parametrize(
    "grader,response,gold",
    [
        ("exact_match", "  hello world  ", "hello world"),
        ("multiple_choice", "The answer is (B)", "B"),
        ("mmlu_pro", "The answer is (C)", "C"),
        ("lighteval_gsm8k", "Some work. #### 42", "42"),
        ("math", "The answer is $\\boxed{1/2}$", "\\frac{1}{2}"),
        ("lighteval_expr", "The answer is 42.", "42"),
        ("lighteval_latex", "The answer is $\\boxed{x^2}$", "$x^2$"),
        ("lighteval_gpqa", "The answer is (A)", "A"),
    ],
)
def test_full_every_grader_id_grades(grader: str, response: str, gold: str) -> None:
    from aiperf.grader_shim import GraderSession

    session = GraderSession()
    _full_hello(session)
    result = session.handle(
        _grade(
            grader=grader,
            items=[{"index": 7, "response": response, "ground_truth": gold}],
        )
    )
    assert result["op"] == "grades"
    (entry,) = result["items"]
    assert entry["index"] == 7
    assert entry["outcome"] == "graded"
    assert set(entry) == {
        "index",
        "outcome",
        "correct",
        "unparsed",
        "confidence",
        "reasoning",
        "extracted_answer",
        "ground_truth",
        "elapsed_ms",
    }
    assert isinstance(entry["correct"], bool)
    assert isinstance(entry["unparsed"], bool)
    assert 0.0 <= entry["confidence"] <= 1.0
    assert entry["elapsed_ms"] >= 0.0
    session.close()


@_FULL_MODE
def test_full_raised_item_carries_only_exception_type() -> None:
    from aiperf.grader_shim import GraderSession

    session = GraderSession()
    _full_hello(session)
    grader = session._grader("exact_match")

    async def broken(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("secret model output must not cross the wire")

    grader.grade = broken  # type: ignore[method-assign]
    result = session.handle(_grade(grader="exact_match"))
    (entry,) = result["items"]
    assert entry == {
        "index": 0,
        "outcome": "raised",
        "exception_type": "ValueError",
    }
    assert "secret" not in json.dumps(result)
    session.close()


@_FULL_MODE
def test_subprocess_exits_promptly_after_shutdown() -> None:
    """The member exits after acknowledging shutdown; the supervisor's
    terminate/kill grace ladder exists for stragglers, not the normal path."""
    script = "import sys\nfrom aiperf.grader_shim import main\nmain()\n"
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(_hello()).encode() + b"\n")
    proc.stdin.flush()
    ready = json.loads(proc.stdout.readline())
    assert ready["op"] == "ready"
    proc.stdin.write(
        json.dumps(
            {"protocol_version": 1, "op": "shutdown", "request_id": "s"}
        ).encode()
        + b"\n"
    )
    proc.stdin.flush()
    acknowledged = json.loads(proc.stdout.readline())
    assert acknowledged["op"] == "acknowledged"
    # stdin stays open; the member must still exit, well inside the
    # supervisor's per-member grace windows.
    proc.wait(timeout=30)
    assert proc.returncode == 0


def _drive_hello(
    monkeypatch: pytest.MonkeyPatch, *, minor: str, unicode_version: str
) -> dict[str, Any]:
    """Run the real hello path and return the identity it emits.

    Everything the identity builder reads is patched to a known-good value, so
    the only thing under test is the ``reference_environment`` computation in
    ``GraderSession._hello`` -- not a copy of it.
    """
    from aiperf import grader_shim
    from aiperf.accuracy.graders import lighteval_grader, math

    monkeypatch.setattr(grader_shim, "_python_implementation", lambda: "cpython")
    monkeypatch.setattr(grader_shim, "_python_minor", lambda: minor)
    monkeypatch.setattr(grader_shim, "_unicode_version", lambda: unicode_version)
    monkeypatch.setattr(
        grader_shim,
        "_package_version",
        lambda name: grader_shim.EXPECTED_PACKAGES.get(name),
    )
    monkeypatch.setattr(grader_shim, "_grader_source_digest", lambda: "0" * 64)
    monkeypatch.setattr(grader_shim, "_lock_digest", lambda: None)
    monkeypatch.setattr(math, "_HAS_SYMPY", True)
    monkeypatch.setattr(math, "_HAS_LATEX2SYMPY", True)
    monkeypatch.setattr(lighteval_grader, "_HAS_LIGHTEVAL", True)

    request = _hello(
        expected={
            "packages": dict(grader_shim.EXPECTED_PACKAGES),
            "python_minor": [minor],
            "implementation": "cpython",
        }
    )
    response = grader_shim.GraderSession().handle(request)
    assert response["op"] == "ready"
    return response["identity"]


def test_hello_emits_reference_flag_only_for_the_matched_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flag the shim actually emits is true exactly at the reference pair.

    Drives ``GraderSession._hello`` rather than a local predicate, so a broken
    identity builder fails here. The older reference pair and both half-moved pairs
    must each emit ``false``.
    """
    from aiperf import grader_shim

    reference_minor = grader_shim.REFERENCE_PYTHON_MINOR
    reference_unicode = grader_shim.REFERENCE_UNICODE_VERSION

    matched = _drive_hello(
        monkeypatch, minor=reference_minor, unicode_version=reference_unicode
    )
    assert matched["reference_environment"] is True
    assert matched["python"]["version"]
    assert matched["python"]["unicode_version"] == reference_unicode

    # The older reference pair, and each half-moved pair.
    for minor, unicode_version in (
        ("3.12", "15.0.0"),
        (reference_minor, "15.0.0"),
        ("3.12", reference_unicode),
    ):
        identity = _drive_hello(
            monkeypatch, minor=minor, unicode_version=unicode_version
        )
        assert identity["reference_environment"] is False, (
            f"{minor}/{unicode_version} must not report as the reference"
        )
