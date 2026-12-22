# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private ``grade/v1`` oracle grader process.

This module is the Python half of the authoritative accuracy grading engine.
The native parent launches it exactly like the planner coprocessor: the fixed
sibling interpreter of the running `aiperf` executable, isolated from user
site-packages and the working directory (``-s -P``; ``-I`` would imply ``-E``
and silently drop ``PYTHONHASHSEED``), a cleared environment, a private empty
working directory, and a dedicated process group.
It serves one pool member's half of the closed ``grade/v1`` protocol: bounded
newline-delimited JSON frames on a reserved private copy of fd 1, with ambient
stdout redirected to stderr.

The process receives only ``(grader id, response text, ground truth)`` triples
and returns the oracle's complete ``GradingResult`` for each. It never loads a
dataset, builds a prompt, contacts an endpoint, reads artifacts, or writes
durable state. Grading calls run on the interpreter's main thread so the
oracle's Lighteval ``SIGALRM`` timeouts work exactly as they do in the oracle.

This module deliberately imports no AIPerf code at module import time; the
vendored grader tree (``aiperf.accuracy``) is imported only inside the
``hello`` handler, after the protocol stream has been reserved, so a cold
import's output cannot corrupt protocol framing.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import stat
import sys
import time
import traceback
import unicodedata
from pathlib import Path
from types import SimpleNamespace
from typing import IO, Any, Final, NoReturn

PROTOCOL_VERSION: Final = 1
MAX_FRAME_BYTES: Final = 64 * 1024 * 1024
MAX_ITEMS_PER_REQUEST: Final = 64
MAX_INDEX: Final = 2**31 - 1
MAX_ERROR_MESSAGE_BYTES: Final = 1024
BUILD_IDENTITY: Final = "aiperf-grader-shim/1"

# The oracle revision the vendored ``aiperf.accuracy`` grader tree was
# synced from. Bump only together with a re-sync of the vendored tree.
ORACLE_REVISION: Final = "62510dc2b2d86a2d7a07be1a4eacdefb03369f89"

# Exact oracle grading-dependency pins. These mirror the ``accuracy``
# optional-dependency group in ``pyproject.toml``; keep the two in step.
EXPECTED_PACKAGES: Final = {
    "sympy": "1.14.0",
    "lighteval": "0.13.0",
    "latex2sympy2-extended": "1.0.6",
    "antlr4-python3-runtime": "4.13.2",
}

# The reference environment the parity corpora were generated in:
# CPython 3.13 with Unicode 15.1.0 and every pin above. An identity carries
# ``reference_environment: true`` only when all three hold.
REFERENCE_PYTHON_MINOR: Final = "3.13"
REFERENCE_UNICODE_VERSION: Final = "15.1.0"

# Closed grader-id → oracle class table. ``code_execution``
# (LiveCodeBench) is deliberately absent: generated code keeps the existing
# native-isolated execution route in both engines.
GRADER_CLASS_PATHS: Final = {
    "exact_match": "aiperf.accuracy.graders.exact_match:ExactMatchGrader",
    "math": "aiperf.accuracy.graders.math:MathGrader",
    "multiple_choice": "aiperf.accuracy.graders.multiple_choice:MultipleChoiceGrader",
    "lighteval_expr": "aiperf.accuracy.graders.lighteval_grader:LightevalExprGrader",
    "lighteval_latex": "aiperf.accuracy.graders.lighteval_grader:LightevalLatexGrader",
    "lighteval_gpqa": "aiperf.accuracy.graders.lighteval_grader:LightevalGPQAGrader",
    "lighteval_gsm8k": "aiperf.accuracy.graders.gsm8k_grader:LightevalGSM8KGrader",
    "mmlu_pro": "aiperf.accuracy.graders.mmlu_pro:MMLUProGrader",
}

# Source-digest walk bounds (the ``accuracy_worker._source_digest`` rules).
_MAX_SOURCE_FILES: Final = 4096
_MAX_SOURCE_FILE_BYTES: Final = 16 * 1024 * 1024
_MAX_SOURCE_BYTES: Final = 128 * 1024 * 1024
_MAX_SOURCE_DEPTH: Final = 32
_MAX_LOCK_BYTES: Final = 64 * 1024 * 1024


class GraderProtocolError(ValueError):
    """One closed-protocol error safe to return to the native parent."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _reject_constant(value: str) -> NoReturn:
    raise GraderProtocolError("invalid_request", f"non-finite JSON number {value!r}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise GraderProtocolError("invalid_request", f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _decode_frame(frame: bytes) -> dict[str, Any]:
    if len(frame) > MAX_FRAME_BYTES:
        raise GraderProtocolError(
            "frame_too_large", "grade frame exceeds 67108864 bytes"
        )
    try:
        value = json.loads(
            frame.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except UnicodeDecodeError as error:
        raise GraderProtocolError(
            "invalid_request", "grade frame is not UTF-8"
        ) from error
    except json.JSONDecodeError as error:
        raise GraderProtocolError(
            "invalid_request", "grade frame is not valid JSON"
        ) from error
    if not isinstance(value, dict):
        raise GraderProtocolError(
            "invalid_request", "grade frame must be one JSON object"
        )
    return value


def _expect_exact(value: dict[str, Any], expected: set[str]) -> None:
    actual = set(value)
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing {sorted(missing)!r}")
        if extra:
            details.append(f"unknown {sorted(extra)!r}")
        raise GraderProtocolError("invalid_request", "; ".join(details))


def _require_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or len(value.encode("utf-8")) > 4096:
        raise GraderProtocolError(
            "invalid_request", f"{name} must be a non-empty bounded string"
        )
    return value


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _python_implementation() -> str:
    return sys.implementation.name


def _python_version() -> str:
    return platform.python_version()


def _python_minor() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _unicode_version() -> str:
    return unicodedata.unidata_version


def _hash_source_file(
    digest: Any, directory_fd: int | Path, name: str, relative: str
) -> tuple[int, int]:
    """Hash one regular file (no-follow, name/size framed) into the digest."""
    from aiperf.rust_shims.accuracy_worker import _source_entry

    with _source_entry(name, parent=directory_fd, directory=False) as source_fd:
        status = os.fstat(source_fd)
        if not stat.S_ISREG(status.st_mode):
            raise ValueError("grader source is not a regular file")
        if status.st_size > _MAX_SOURCE_FILE_BYTES:
            raise ValueError("grader source exceeds size limit")
        encoded_name = os.fsencode(relative)
        digest.update(len(encoded_name).to_bytes(8, "big"))
        digest.update(encoded_name)
        digest.update(status.st_size.to_bytes(8, "big"))
        remaining = status.st_size
        while remaining:
            chunk = os.read(source_fd, min(remaining, 64 * 1024))
            if not chunk:
                raise ValueError("grader source changed during read")
            digest.update(chunk)
            remaining -= len(chunk)
        if os.read(source_fd, 1):
            raise ValueError("grader source changed during read")
        return 1, status.st_size


def _grader_source_digest() -> str:
    """Bind the vendored grader modules and this shim actually imported.

    Bounded, no-follow, sorted digest over ``accuracy/graders/*.py``,
    ``accuracy/models.py``, and ``grader_shim.py`` beneath the installed
    ``aiperf`` package root (the ``accuracy_worker._source_digest`` walk rules,
    scoped to the grading surface).
    """
    # The evaluator's entry primitive retains directory fds on POSIX and
    # non-reparse, write/delete-denying ancestor handles on Windows. Import it
    # only after stdout reservation, like the grader tree itself.
    from aiperf.rust_shims.accuracy_worker import _source_entry

    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    file_count = 0
    total_bytes = 0

    def add_file(directory_fd: int | Path, name: str, relative: str) -> None:
        nonlocal file_count, total_bytes
        files, bytes_hashed = _hash_source_file(digest, directory_fd, name, relative)
        file_count += files
        total_bytes += bytes_hashed
        if file_count > _MAX_SOURCE_FILES or total_bytes > _MAX_SOURCE_BYTES:
            raise ValueError("grader source exceeds size limit")

    def visit(directory_fd: int | Path, prefix: str, depth: int) -> None:
        if depth > _MAX_SOURCE_DEPTH:
            raise ValueError("grader source tree exceeds depth limit")
        with os.scandir(directory_fd) as entries:
            children = sorted(entries, key=lambda entry: entry.name)
        for entry in children:
            if entry.is_symlink():
                raise ValueError("grader source tree contains a symlink")
            relative = f"{prefix}/{entry.name}"
            if entry.is_dir(follow_symlinks=False):
                with _source_entry(
                    entry.name, parent=directory_fd, directory=True
                ) as child_fd:
                    visit(child_fd, relative, depth + 1)
            elif entry.name.endswith(".py"):
                add_file(directory_fd, entry.name, relative)

    try:
        with _source_entry(root, directory=True) as root_fd:
            with _source_entry(
                "accuracy", parent=root_fd, directory=True
            ) as accuracy_fd:
                with _source_entry(
                    "graders", parent=accuracy_fd, directory=True
                ) as graders_fd:
                    visit(graders_fd, "accuracy/graders", 0)
                add_file(accuracy_fd, "models.py", "accuracy/models.py")
            add_file(root_fd, Path(__file__).name, Path(__file__).name)
    except (OSError, ValueError):
        raise GraderProtocolError(
            "internal", "grader source identity unavailable"
        ) from None
    return digest.hexdigest()


def _lock_digest() -> str | None:
    """Digest the repository's ``uv.lock`` when running from a checkout.

    In an installed environment (wheel or venv) no lock file is reachable and
    the identity records null, matching the evaluator worker's nullable lock
    digest. Never follows symlinks and never fails the handshake.
    """
    root = Path(__file__).resolve().parents[2]
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    try:
        root_fd = os.open(root, directory_flags | nofollow)
    except OSError:
        return None
    try:
        try:
            lock_fd = os.open(
                "uv.lock", os.O_RDONLY | nofollow | os.O_NONBLOCK, dir_fd=root_fd
            )
        except OSError:
            return None
        try:
            status = os.fstat(lock_fd)
            if not stat.S_ISREG(status.st_mode) or status.st_size > _MAX_LOCK_BYTES:
                return None
            digest = hashlib.sha256()
            remaining = status.st_size
            while remaining:
                chunk = os.read(lock_fd, min(remaining, 64 * 1024))
                if not chunk:
                    return None
                digest.update(chunk)
                remaining -= len(chunk)
            return digest.hexdigest()
        except OSError:
            return None
        finally:
            os.close(lock_fd)
    finally:
        os.close(root_fd)


class GraderSession:
    """One persistent, closed grade/v1 session on the interpreter's main thread."""

    def __init__(self) -> None:
        self._graders: dict[str, Any] = {}
        self._run_facade: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = False
        self._closed = False

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        if not isinstance(op, str):
            raise GraderProtocolError("invalid_request", "op is required")
        if request.get("protocol_version") != PROTOCOL_VERSION:
            raise GraderProtocolError(
                "unsupported_version", "unsupported grade protocol version"
            )
        if op == "hello":
            return self._hello(request)
        if not self._ready:
            raise GraderProtocolError(
                "invalid_request", "hello must be the first request"
            )
        if op == "shutdown":
            _expect_exact(request, {"protocol_version", "op", "request_id"})
            _require_string(request["request_id"], "request_id")
            self._closed = True
            return self._response(request, "acknowledged")
        if self._closed:
            raise GraderProtocolError("invalid_request", "shutdown is terminal")
        if op == "grade":
            return self._grade(request)
        raise GraderProtocolError("invalid_request", "op is unsupported")

    def _hello(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._ready:
            raise GraderProtocolError("invalid_request", "hello is only legal once")
        _expect_exact(request, {"protocol_version", "op", "request_id", "expected"})
        _require_string(request["request_id"], "request_id")
        expected = request["expected"]
        if not isinstance(expected, dict):
            raise GraderProtocolError(
                "invalid_request", "hello.expected must be an object"
            )
        _expect_exact(expected, {"packages", "python_minor", "implementation"})

        implementation = expected["implementation"]
        if not isinstance(implementation, str) or not implementation:
            raise GraderProtocolError(
                "invalid_request", "expected.implementation must be a string"
            )
        if _python_implementation() != implementation:
            raise GraderProtocolError(
                "unsupported_version",
                f"interpreter implementation {_python_implementation()!r} does not "
                f"match expected {implementation!r}",
            )
        accepted_minors = expected["python_minor"]
        if (
            not isinstance(accepted_minors, list)
            or not accepted_minors
            or any(not isinstance(minor, str) for minor in accepted_minors)
        ):
            raise GraderProtocolError(
                "invalid_request",
                "expected.python_minor must be a non-empty array of strings",
            )
        if _python_minor() not in accepted_minors:
            raise GraderProtocolError(
                "unsupported_version",
                f"interpreter version {_python_version()!r} is outside the "
                "product's supported range",
            )

        expected_packages = expected["packages"]
        if not isinstance(expected_packages, dict):
            raise GraderProtocolError(
                "invalid_request", "expected.packages must be an object"
            )
        mismatches: list[str] = []
        for name, pin in expected_packages.items():
            if not isinstance(name, str) or not isinstance(pin, str):
                raise GraderProtocolError(
                    "invalid_request",
                    "expected.packages maps names to version strings",
                )
            actual = _package_version(name)
            if actual is None:
                mismatches.append(f"{name} is not installed")
            elif actual != pin:
                mismatches.append(f"{name}=={actual} (expected {pin})")
        if mismatches:
            raise GraderProtocolError(
                "pin_mismatch",
                "grader dependency pins not satisfied: " + "; ".join(mismatches),
            )

        # Cold-import the vendored grader tree here (after the pin gate) and
        # refuse degraded semantics: the oracle's silent ``stdlib-fallback``
        # math mode or a missing Lighteval would produce non-oracle verdicts.
        # Only the modules the requested grader actually uses are checked, so
        # a pure-regex grader starts on a plain wheel install.
        needed = set(expected_packages)
        degraded = []
        if needed:
            from aiperf.accuracy.graders import math as _math_grader

            if not _math_grader._HAS_SYMPY:
                degraded.append("math._HAS_SYMPY")
            if not _math_grader._HAS_LATEX2SYMPY:
                degraded.append("math._HAS_LATEX2SYMPY")
        if "lighteval" in needed:
            from aiperf.accuracy.graders import lighteval_grader as _lighteval_grader

            if not _lighteval_grader._HAS_LIGHTEVAL:
                degraded.append("lighteval_grader._HAS_LIGHTEVAL")
        if degraded:
            raise GraderProtocolError(
                "degraded_mode",
                "optional grader dependencies unavailable: " + ", ".join(degraded),
            )

        packages = {
            name: version
            for name in EXPECTED_PACKAGES
            if (version := _package_version(name)) is not None
        }
        identity = {
            "build_identity": BUILD_IDENTITY,
            "oracle_revision": ORACLE_REVISION,
            "grader_source_sha256": _grader_source_digest(),
            "python": {
                "implementation": _python_implementation(),
                "version": _python_version(),
                "unicode_version": _unicode_version(),
            },
            "packages": packages,
            "optional_dependency_mode": "full",
            "graders": sorted(GRADER_CLASS_PATHS),
            "hash_seed": os.environ.get("PYTHONHASHSEED"),
            "lock_sha256": _lock_digest(),
            "reference_environment": (
                _python_implementation() == "cpython"
                and _python_minor() == REFERENCE_PYTHON_MINOR
                and _unicode_version() == REFERENCE_UNICODE_VERSION
                and all(
                    packages.get(name) == pin for name, pin in EXPECTED_PACKAGES.items()
                )
            ),
        }
        self._ready = True
        return self._response(request, "ready", identity=identity)

    def _grader(self, grader_id: str) -> Any:
        grader = self._graders.get(grader_id)
        if grader is None:
            module_path, _, class_name = GRADER_CLASS_PATHS[grader_id].partition(":")
            module = importlib.import_module(module_path)
            grader_class = getattr(module, class_name)
            grader_class.check_available()
            if self._run_facade is None:
                # Graders store ``run`` without reading it (``BaseGrader``) or
                # read only ``run.cfg.accuracy`` (Lighteval base); the minimal
                # facade is exactly what the parity replay tool uses.
                self._run_facade = SimpleNamespace(cfg=SimpleNamespace(accuracy=None))
            grader = grader_class(run=self._run_facade)
            self._graders[grader_id] = grader
        return grader

    def _grade(self, request: dict[str, Any]) -> dict[str, Any]:
        _expect_exact(
            request, {"protocol_version", "op", "request_id", "grader", "items"}
        )
        _require_string(request["request_id"], "request_id")
        grader_id = _require_string(request["grader"], "grader")
        if grader_id not in GRADER_CLASS_PATHS:
            raise GraderProtocolError(
                "unknown_grader", f"grader {grader_id!r} is not served"
            )
        items = request["items"]
        if not isinstance(items, list) or not 1 <= len(items) <= MAX_ITEMS_PER_REQUEST:
            raise GraderProtocolError(
                "invalid_request", "grade.items must hold 1..=64 entries"
            )
        parsed: list[tuple[int, str, str]] = []
        seen: set[int] = set()
        for position, item in enumerate(items):
            if not isinstance(item, dict):
                raise GraderProtocolError(
                    "invalid_request", f"grade.items[{position}] must be an object"
                )
            _expect_exact(item, {"index", "response", "ground_truth"})
            index = item["index"]
            if isinstance(index, bool) or not isinstance(index, int):
                raise GraderProtocolError(
                    "invalid_request",
                    f"grade.items[{position}].index must be an integer",
                )
            if not 0 <= index <= MAX_INDEX:
                raise GraderProtocolError(
                    "invalid_request", f"grade.items[{position}].index is out of range"
                )
            if index in seen:
                raise GraderProtocolError(
                    "invalid_request", f"grade item index {index} is duplicated"
                )
            seen.add(index)
            response = item["response"]
            ground_truth = item["ground_truth"]
            if not isinstance(response, str) or not isinstance(ground_truth, str):
                raise GraderProtocolError(
                    "invalid_request", f"grade.items[{position}] fields must be strings"
                )
            parsed.append((index, response, ground_truth))

        grader = self._grader(grader_id)
        results: list[dict[str, Any]] = []
        for index, response, ground_truth in parsed:
            start = time.perf_counter()
            try:
                outcome = self._grade_on_main_thread(grader, response, ground_truth)
            except Exception as error:
                # Mirror the oracle's record processor: only the exception's
                # class name crosses the wire; message and traceback stay on
                # stderr (they may echo model output), which Rust drains
                # without retaining content.
                traceback.print_exc(file=sys.stderr)
                results.append(
                    {
                        "index": index,
                        "outcome": "raised",
                        "exception_type": type(error).__name__,
                    }
                )
                continue
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            results.append(_graded_entry(index, outcome, elapsed_ms))
        return self._response(request, "grades", items=results)

    def _grade_on_main_thread(
        self, grader: Any, response: str, ground_truth: str
    ) -> Any:
        """Drive one grading call on the interpreter's main thread.

        Lighteval's extraction/comparison timeouts use ``signal.alarm``, which
        only functions on the main thread; the shim therefore never grades on a
        worker thread.
        """
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        return self._loop.run_until_complete(grader.grade(response, ground_truth))

    def close(self) -> None:
        if self._loop is not None:
            self._loop.close()
            self._loop = None

    @property
    def closed(self) -> bool:
        """True once a shutdown has been acknowledged; the session is terminal
        and the process exits after the acknowledged frame is written."""
        return self._closed

    def _response(
        self, request: dict[str, Any], op: str, **fields: Any
    ) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "op": op,
            "request_id": request["request_id"],
            **fields,
        }


def _graded_entry(index: int, result: Any, elapsed_ms: float) -> dict[str, Any]:
    """Project the oracle ``GradingResult`` onto the closed wire shape."""
    confidence = float(result.confidence)
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise GraderProtocolError(
            "unencodable_result", "grader returned a confidence outside [0, 1]"
        )
    return {
        "index": index,
        "outcome": "graded",
        "correct": bool(result.correct),
        "unparsed": bool(result.unparsed),
        "confidence": confidence,
        "reasoning": str(result.reasoning),
        "extracted_answer": str(result.extracted_answer),
        "ground_truth": str(result.ground_truth),
        "elapsed_ms": round(elapsed_ms, 3),
    }


def _encode_response(response: dict[str, Any]) -> bytes:
    return json.dumps(
        response,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _reserve_protocol_stdout() -> IO[bytes]:
    """Keep one private protocol stream and redirect all ambient stdout to logs."""
    protocol_fd = os.dup(sys.stdout.fileno())
    protocol_stdout = open(  # noqa: SIM115 - main() owns this process-lifetime stream
        protocol_fd,
        mode="wb",
        buffering=8 * 1024,
        closefd=True,
    )
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    return protocol_stdout


def _bounded_error_message(message: str) -> str:
    encoded = message.encode("utf-8", errors="replace")
    if len(encoded) <= MAX_ERROR_MESSAGE_BYTES:
        return message
    # Decode drops only an incomplete trailing code point; substituting a
    # replacement character instead could re-expand past the bound.
    return encoded[:MAX_ERROR_MESSAGE_BYTES].decode("utf-8", errors="ignore")


def main() -> None:
    """Serve one bounded line-delimited grade/v1 session on reserved fd 1."""
    protocol_stdout = _reserve_protocol_stdout()
    session = GraderSession()
    input_buffer = sys.stdin.buffer
    try:
        while True:
            line = input_buffer.readline(MAX_FRAME_BYTES + 2)
            if not line:
                return
            request_id = ""
            is_terminal_frame_error = False
            try:
                if not line.endswith(b"\n"):
                    is_terminal_frame_error = True
                    raise GraderProtocolError(
                        "frame_too_large", "grade frame exceeds 67108864 bytes"
                    )
                request = _decode_frame(line[:-1])
                if isinstance(request.get("request_id"), str):
                    request_id = request["request_id"]
                response = session.handle(request)
            except GraderProtocolError as error:
                response = {
                    "protocol_version": PROTOCOL_VERSION,
                    "op": "error",
                    "request_id": request_id,
                    "code": error.code,
                    "message": _bounded_error_message(error.message),
                }
            except Exception as error:  # fail closed; never die mute
                print(
                    f"grader shim internal error: {type(error).__name__}",
                    file=sys.stderr,
                )
                response = {
                    "protocol_version": PROTOCOL_VERSION,
                    "op": "error",
                    "request_id": request_id,
                    "code": "internal",
                    "message": f"internal grader fault: {type(error).__name__}",
                }
            try:
                encoded = _encode_response(response)
            except (UnicodeEncodeError, ValueError):
                encoded = _encode_response(
                    {
                        "protocol_version": PROTOCOL_VERSION,
                        "op": "error",
                        "request_id": request_id,
                        "code": "unencodable_result",
                        "message": "grading result could not be encoded as UTF-8 JSON",
                    }
                )
            if len(encoded) > MAX_FRAME_BYTES:
                encoded = _encode_response(
                    {
                        "protocol_version": PROTOCOL_VERSION,
                        "op": "error",
                        "request_id": request_id,
                        "code": "frame_too_large",
                        "message": "grade response exceeds 67108864 bytes",
                    }
                )
            protocol_stdout.write(encoded + b"\n")
            protocol_stdout.flush()
            # A terminal frame error or an acknowledged shutdown ends the
            # session: the member exits promptly instead of lingering in the
            # read loop until the supervisor's stdin close or the teardown
            # ladder's signals.
            if is_terminal_frame_error or session.closed:
                return
    finally:
        session.close()
        protocol_stdout.close()


if __name__ == "__main__":
    main()
