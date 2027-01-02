# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import stat
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call

import pytest

from aiperf.accuracy.graders._codegen_worker_client import CodegenWorkerError
from aiperf.rust_shims import accuracy_worker as worker_module
from aiperf.rust_shims.accuracy_worker import AccuracyWorker, _Problem, _Registration
from aiperf.rust_shims.codegen_worker_supervisor import worker_command


@contextmanager
def _windows_path_double(path: Path, *, directory: bool) -> Iterator[None]:
    """Linux-capable path-walk double, NOT proof of Win32 handle/locking behavior."""
    info = path.lstat()
    if (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & 0x400
        or stat.S_ISDIR(info.st_mode) != directory
    ):
        raise ValueError("source link or wrong type")
    yield


@pytest.fixture(params=["native", "windows-path-double"])
def source_backend(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Exercise the path walker locally and in real child processes."""
    if request.param == "native":
        return ""
    monkeypatch.setattr(worker_module, "_SOURCE_DIRECTORY_FDS", False)
    monkeypatch.setattr(worker_module, "_windows_source_handle", _windows_path_double)
    return (
        "import stat\nfrom contextlib import contextmanager\n"
        "from collections.abc import Iterator\nfrom pathlib import Path\n"
        + inspect.getsource(_windows_path_double)
        + "\nworker._SOURCE_DIRECTORY_FDS = False\n"
        "worker._windows_source_handle = _windows_path_double\n"
    )


def test_stdio_reserves_stdout_for_correlated_protocol_messages(
    source_backend: str,
) -> None:
    requests = "\n".join(
        [
            json.dumps({"id": 7, "op": "hello", "protocol": 1}),
            json.dumps({"id": 8, "op": "shutdown"}),
            "",
        ]
    )
    command = [sys.executable, "-u", "-m", "aiperf.rust_shims.accuracy_worker"]
    if source_backend:
        command = [
            sys.executable,
            "-u",
            "-c",
            "from aiperf.rust_shims import accuracy_worker as worker\n"
            + source_backend
            + "raise SystemExit(worker.serve())\n",
        ]
    completed = subprocess.run(
        command,
        input=requests,
        text=True,
        capture_output=True,
        check=True,
    )
    responses = [json.loads(line) for line in completed.stdout.splitlines()]
    assert [response["id"] for response in responses] == [7, 8]
    assert all(response["ok"] for response in responses)
    assert responses[0]["result"]["protocol"] == 1
    assert responses[1]["result"] == {"shutdown": True}
    assert completed.stderr == ""


def test_stdio_redirects_python_and_file_descriptor_noise_to_stderr() -> None:
    script = """
import os
from aiperf.rust_shims import accuracy_worker as worker

original_hello = worker.AccuracyWorker.hello

def noisy_hello(self, protocol):
    print("python-noise", flush=True)
    os.write(1, b"descriptor-noise\\n")
    return original_hello(self, protocol)

worker.AccuracyWorker.hello = noisy_hello
raise SystemExit(worker.serve())
"""
    requests = "\n".join(
        [
            json.dumps({"id": 1, "op": "hello", "protocol": 1}),
            json.dumps({"id": 2, "op": "shutdown"}),
            "",
        ]
    )
    completed = subprocess.run(
        [sys.executable, "-u", "-c", script],
        input=requests,
        text=True,
        capture_output=True,
        check=True,
    )
    responses = [json.loads(line) for line in completed.stdout.splitlines()]
    assert [response["id"] for response in responses] == [1, 2]
    assert "python-noise" in completed.stderr
    assert "descriptor-noise" in completed.stderr


def test_handshake_reports_source_lock_packages_and_runtime(
    source_backend: str,
) -> None:
    identity = AccuracyWorker().hello(1)
    package_root = Path(worker_module.__file__).resolve().parent.parent
    source_digest = hashlib.sha256()
    for subtree in ("accuracy", "rust_shims"):
        for source in sorted((package_root / subtree).rglob("*.py")):
            relative = source.relative_to(package_root).as_posix().encode()
            payload = source.read_bytes()
            source_digest.update(len(relative).to_bytes(8, "big"))
            source_digest.update(relative)
            source_digest.update(len(payload).to_bytes(8, "big"))
            source_digest.update(payload)
    assert identity["worker_source_sha256"] == source_digest.hexdigest()
    assert identity["dependency_lock_sha256"] is None
    assert identity["python_executable"] == sys.executable
    assert set(worker_module._LOCKED_PACKAGE_VERSIONS) <= set(identity["packages"])


@pytest.mark.parametrize(
    "source",
    [
        "graders/exact_match.py",
        "benchmarks/mmlu.py",
        "../rust_shims/accuracy_worker.py",
    ],
)
def test_separate_worker_processes_detect_accuracy_source_drift(
    tmp_path: Path, source: str, source_backend: str
) -> None:
    package_root = tmp_path / "aiperf"
    for subtree in ("accuracy/graders", "accuracy/benchmarks", "rust_shims"):
        (package_root / subtree).mkdir(parents=True)
    (package_root / "rust_shims" / "accuracy_worker.py").write_text("shim\n")
    changed_source = package_root / "accuracy" / source
    changed_source.write_text("original implementation\n")
    script = """
import json
import sys
from pathlib import Path
from aiperf.rust_shims import accuracy_worker as worker

source_digest = worker._source_digest
worker._source_digest = lambda: source_digest(Path(sys.argv[1]))
print(json.dumps(worker.AccuracyWorker().hello(1)))
"""

    def identity() -> dict[str, Any]:
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "from aiperf.rust_shims import accuracy_worker as worker\n"
                + source_backend
                + script,
                str(package_root),
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(completed.stdout)

    producer = identity()
    changed_source.write_text("changed implementation\n")
    consumer = identity()
    assert producer["worker_source_sha256"] != consumer["worker_source_sha256"]
    assert {
        key: value for key, value in producer.items() if key != "worker_source_sha256"
    } == {
        key: value for key, value in consumer.items() if key != "worker_source_sha256"
    }


@pytest.mark.parametrize(
    ("attributes", "directory", "accepted"),
    [
        (0x10, True, True),
        (0x80, False, True),
        (0x410, True, False),
        (0x480, False, False),
        (0x10, False, False),
        (0x80, True, False),
    ],
)
def test_windows_handle_api_double_rejects_reparse_points_and_closes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attributes: int,
    directory: bool,
    accepted: bool,
) -> None:
    """Win32 API argument/cleanup double; native Windows locking is not simulated."""
    import ctypes
    from ctypes import wintypes

    def information(_handle: int, kind: int, buffer: Any, size: int) -> bool:
        assert kind == 9
        assert size == 2 * ctypes.sizeof(wintypes.DWORD)
        buffer._obj[0] = attributes
        return True

    kernel = SimpleNamespace(
        CreateFileW=MagicMock(return_value=19),
        GetFileInformationByHandleEx=MagicMock(side_effect=information),
        CloseHandle=MagicMock(return_value=True),
    )
    monkeypatch.setattr(ctypes, "WinDLL", MagicMock(return_value=kernel), raising=False)
    path = tmp_path / "source"
    if accepted:
        with worker_module._windows_source_handle(path, directory=directory):
            kernel.CloseHandle.assert_not_called()
    else:
        with (
            pytest.raises(ValueError, match="reparse point or wrong type"),
            worker_module._windows_source_handle(path, directory=directory),
        ):
            pytest.fail("must not expose a reparse point or wrong entry type")
    kernel.CreateFileW.assert_called_once_with(
        str(path), 0x81 if directory else 0x80000000, 1, None, 3, 0x02200000, None
    )
    kernel.CloseHandle.assert_called_once_with(19)


def _windows_mutate_directory(
    path: Path, destination: Path, operation: str
) -> dict[str, int | None]:
    """Attempt a real mutation from a separate process, not a sharing API double."""
    script = r"""
import ctypes
import json
import os
import struct
import sys
from ctypes import wintypes

path, destination, operation = sys.argv[1:]
try:
    if operation == "rename":
        os.rename(path, destination)
    else:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                           wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                           wintypes.HANDLE)
        create.restype = wintypes.HANDLE
        ioctl = kernel.DeviceIoControl
        ioctl.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID,
                          wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                          ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID)
        ioctl.restype = wintypes.BOOL
        close = kernel.CloseHandle
        close.argtypes = (wintypes.HANDLE,)
        close.restype = wintypes.BOOL
        # GENERIC_WRITE, full sharing, OPEN_EXISTING, open the directory itself.
        handle = create(path, 0x40000000, 7, None, 3, 0x02200000, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            substitute = ("\\??\\" + destination).encode("utf-16-le")
            display = destination.encode("utf-16-le")
            names = substitute + b"\0\0" + display + b"\0\0"
            mount = struct.pack("<HHHH", 0, len(substitute),
                                len(substitute) + 2, len(display)) + names
            # IO_REPARSE_TAG_MOUNT_POINT, then FSCTL_SET_REPARSE_POINT.
            data = struct.pack("<IHH", 0xA0000003, len(mount), 0) + mount
            buffer = ctypes.create_string_buffer(data)
            returned = wintypes.DWORD()
            if not ioctl(handle, 0x000900A4, buffer, len(data), None, 0,
                         ctypes.byref(returned), None):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            close(handle)
except OSError as error:
    print(json.dumps({"winerror": error.winerror}))
else:
    print(json.dumps({"winerror": None}))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(path), str(destination), operation],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return json.loads(result.stdout)


@pytest.mark.skipif(sys.platform != "win32", reason="requires native Windows sharing")
@pytest.mark.parametrize("operation", ["rename", "junction"])
def test_windows_source_directory_excludes_native_mutation(
    tmp_path: Path, operation: str
) -> None:
    """GitHub Windows legs prove real rename and in-place junction exclusion.

    Successful controls before and after custody prevent permissions, a malformed
    reparse buffer or unsupported filesystem from masquerading as exclusion.
    """
    control = tmp_path / "control"
    protected = tmp_path / "protected"
    destination = tmp_path / "destination"
    control_destination = tmp_path / "control-destination"
    control.mkdir()
    protected.mkdir()
    if operation == "junction":
        for target in (destination, control_destination):
            target.mkdir()
            (target / "marker").write_text("target", encoding="utf-8")
    assert _windows_mutate_directory(control, control_destination, operation) == {
        "winerror": None
    }
    with worker_module._source_entry(protected, directory=True):
        assert _windows_mutate_directory(protected, destination, operation) == {
            "winerror": 32  # ERROR_SHARING_VIOLATION, not an unrelated access failure.
        }
        assert not protected.lstat().st_file_attributes & 0x400
    assert _windows_mutate_directory(protected, destination, operation) == {
        "winerror": None
    }
    if operation == "junction":
        try:
            assert protected.lstat().st_file_attributes & 0x400
            assert (protected / "marker").read_text(encoding="utf-8") == "target"
        finally:
            # Remove only the reparse entries, never the target directories.
            control.rmdir()
            protected.rmdir()
    else:
        assert not protected.exists()
        assert destination.is_dir()


def test_windows_path_walk_keeps_ancestors_live_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A handle-lifetime double checks custody, not native Windows sharing semantics."""
    for subtree in ("accuracy", "rust_shims"):
        (tmp_path / subtree).mkdir()
    (tmp_path / "accuracy" / "source.py").write_bytes(b"# source\n")
    live: list[Path] = []

    @contextmanager
    def handle(path: Path, *, directory: bool) -> Iterator[None]:
        if path.parent != path:
            assert path.parent in live
        live.append(path)
        try:
            if not directory:
                raise OSError("open failed")
            yield
        finally:
            assert live.pop() == path

    monkeypatch.setattr(worker_module, "_SOURCE_DIRECTORY_FDS", False)
    monkeypatch.setattr(worker_module, "_windows_source_handle", handle)
    with pytest.raises(RuntimeError, match="source identity unavailable"):
        worker_module._source_digest(tmp_path)
    assert live == []


def test_source_digest_preserves_binary_bytes(
    tmp_path: Path, source_backend: str
) -> None:
    for subtree in ("accuracy", "rust_shims"):
        (tmp_path / subtree).mkdir()
    source = tmp_path / "accuracy" / "source.py"
    payload = b"# source\r\n# control-z: \x1a\n"
    source.write_bytes(payload)
    name = b"accuracy/source.py"
    expected = hashlib.sha256(
        len(name).to_bytes(8, "big") + name + len(payload).to_bytes(8, "big") + payload
    ).hexdigest()
    assert worker_module._source_digest(tmp_path) == expected
    source.write_bytes(payload.replace(b"\r\n", b"\n"))
    assert worker_module._source_digest(tmp_path) != expected


@pytest.mark.parametrize("link", ["root", "subtree", "directory", "source"])
def test_source_digest_rejects_links_at_each_boundary(
    tmp_path: Path,
    source_backend: str,
    link: str,
) -> None:
    root = tmp_path / "package"
    root.mkdir()
    for subtree in ("accuracy", "rust_shims"):
        (root / subtree).mkdir()
    target = tmp_path / "target"
    target.mkdir()
    if link == "root":
        linked = tmp_path / "linked-package"
        linked.symlink_to(root, target_is_directory=True)
        root = linked
    elif link == "subtree":
        (root / "accuracy").rmdir()
        (root / "accuracy").symlink_to(target, target_is_directory=True)
    elif link == "directory":
        (root / "accuracy" / "linked").symlink_to(target, target_is_directory=True)
    else:
        source = target / "source.py"
        source.write_text("# target\n")
        (root / "accuracy" / "source.py").symlink_to(source)
    with pytest.raises(RuntimeError, match="source identity unavailable"):
        worker_module._source_digest(root)


def test_source_digest_refuses_symlink_and_oversized_source(
    tmp_path: Path,
    source_backend: str,
) -> None:
    package_root = tmp_path / "aiperf"
    (package_root / "accuracy" / "graders").mkdir(parents=True)
    (package_root / "rust_shims").mkdir()
    grader = package_root / "accuracy" / "graders" / "exact_match.py"
    grader.symlink_to(tmp_path / "untrusted.py")
    with pytest.raises(RuntimeError, match="source identity unavailable"):
        worker_module._source_digest(package_root)
    grader.unlink()
    grader.write_bytes(b"x" * (worker_module._MAX_SOURCE_FILE_BYTES + 1))
    with pytest.raises(RuntimeError, match="source identity unavailable"):
        worker_module._source_digest(package_root)


@pytest.mark.parametrize(
    ("authored", "expected"),
    [
        ("mmlu-pro", "mmlu-pro"),
        (" MMLU_PRO\t", "mmlu-pro"),
        ("math_500", "math-500"),
        ("GPQA_DIAMOND", "gpqa-diamond"),
        ("lcb_codegeneration", "lcb-codegeneration"),
        (" GSM8K ", "gsm8k"),
        ("\x1cMMLU\x1f", "mmlu"),
        ("unknown__benchmark", "unknown--benchmark"),
        ("İ_UNKNOWN", "i̇-unknown"),
    ],
)
def test_benchmark_canonicalization_preserves_python_spellings(
    authored: str, expected: str
) -> None:
    assert worker_module._canonical_benchmark(authored) == expected


def test_pinned_dataset_adapter_injects_and_enforces_revision() -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def loader(*args: Any, **kwargs: Any) -> str:
        calls.append((args, kwargs))
        return "dataset"

    pinned = worker_module._pinned_dataset_loader(loader, "a" * 40)
    assert pinned("repo", split="test") == "dataset"
    assert calls == [(("repo",), {"split": "test", "revision": "a" * 40})]
    with pytest.raises(ValueError, match="canonical worker requires"):
        pinned("repo", revision="b" * 40)


def test_lcb_release_file_mapping_matches_pinned_dataset_script() -> None:
    assert worker_module._lcb_release_files("v1") == ["test.jsonl"]
    assert worker_module._lcb_release_files("v4_v5") == [
        "test4.jsonl",
        "test5.jsonl",
    ]
    assert worker_module._lcb_release_files("release_v3") == [
        "test.jsonl",
        "test2.jsonl",
        "test3.jsonl",
    ]
    assert worker_module._lcb_release_files("release_latest")[-1] == "test6.jsonl"
    with pytest.raises(ValueError, match="unsupported LiveCodeBench release"):
        worker_module._lcb_release_files("v6_v2")


def test_lcb_adapter_uses_pinned_raw_files_without_remote_script() -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def loader(*args: Any, **kwargs: Any) -> str:
        calls.append((args, kwargs))
        return "dataset"

    registration = worker_module._REGISTRATIONS["lcb-codegeneration"]
    adapted = worker_module._lcb_script_free_dataset_loader(loader, registration)
    assert (
        adapted(
            registration.dataset_repository,
            "v4_v5",
            split="test",
            trust_remote_code=True,
        )
        == "dataset"
    )
    base = (
        "https://huggingface.co/datasets/"
        f"{registration.dataset_repository}/resolve/{registration.dataset_revision}"
    )
    assert calls == [
        (
            ("json",),
            {
                "data_files": {"test": [f"{base}/test4.jsonl", f"{base}/test5.jsonl"]},
                "split": "test",
            },
        )
    ]


def test_every_inherited_dataset_has_an_immutable_revision() -> None:
    for registration in worker_module._REGISTRATIONS.values():
        assert len(registration.dataset_revision) == 40
        int(registration.dataset_revision, 16)
        assert registration.dataset_repository
        assert registration.evaluation_splits


def test_grader_overrides_resolve_from_the_fixed_worker_table() -> None:
    """The supervised worker does not depend on the Python plugin registry."""
    assert (
        worker_module._grader_class_for_override("exact-match").__name__
        == "ExactMatchGrader"
    )
    assert (
        worker_module._grader_class_for_override("multiple_choice").__name__
        == "MultipleChoiceGrader"
    )


def test_problem_pages_never_expose_worker_ground_truth() -> None:
    worker = AccuracyWorker()
    worker._benchmark = "fixture"
    worker._problems = [
        _Problem(
            problem_id="opaque",
            task="task",
            prompt="prompt",
            messages=[{"role": "user", "content": "prompt"}],
            generation={
                "max_tokens": 1,
                "temperature": 0.0,
                "top_p": 1.0,
                "stop": [],
            },
            ground_truth="private",
        )
    ]
    page = worker.next_problems(0, 10)
    assert page["done"] is True
    assert "ground_truth" not in page["items"][0]


@pytest.mark.asyncio
async def test_prepared_accuracy_import_grades_without_reopening_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StubGrader:
        @staticmethod
        def check_available() -> None:
            pass

        def __init__(self, run: Any) -> None:
            self.run = run

        async def grade(self, response: str, ground_truth: str) -> Any:
            return SimpleNamespace(
                correct=response == ground_truth,
                unparsed=False,
                confidence=1.0 if response == ground_truth else 0.0,
                reasoning="fixture",
                extracted_answer=response,
                model_dump=lambda: {
                    "correct": response == ground_truth,
                    "unparsed": False,
                    "confidence": 1.0 if response == ground_truth else 0.0,
                    "reasoning": "fixture",
                    "extracted_answer": response,
                },
            )

    monkeypatch.setattr(worker_module, "_verify_locked_environment", lambda: None)
    monkeypatch.setattr(
        worker_module, "_grader_class_for_override", lambda _name: StubGrader
    )
    original = AccuracyWorker()
    original._benchmark = "mmlu"
    original._dataset_identity = {"benchmark": "mmlu", "provider": "fixture"}
    original._problems = [
        _Problem(
            problem_id="opaque",
            task="task",
            prompt="prompt",
            messages=[{"role": "user", "content": "prompt"}],
            generation={"max_tokens": 1, "temperature": 0.0, "top_p": 1.0},
            ground_truth="private answer",
        )
    ]
    exported = original.export_prepared(0, 1)
    assert exported["items"][0]["ground_truth"] == "private answer"
    assert "ground_truth" not in original.next_problems(0, 1)["items"][0]

    restored = AccuracyWorker()

    async def no_source(*_args: Any) -> None:
        raise AssertionError("restoration must not load the benchmark source")

    monkeypatch.setattr(restored, "_load_inherited", no_source)
    await restored.import_prepared_begin(
        {
            "benchmark": "mmlu",
            "dataset": original._dataset_identity,
            "problem_count": 1,
            "grader_override": "exact_match",
            "config": {"seed": 17},
        }
    )
    with pytest.raises(ValueError, match="does not match"):
        restored.import_prepared_finish()
    assert restored.import_prepared_page(exported["items"]) == {"imported": 1}
    with pytest.raises(ValueError, match="exceeds declared count"):
        restored.import_prepared_page(exported["items"])
    assert restored.import_prepared_finish()["problem_count"] == 1
    graded = await restored.grade_batch(
        [{"problem_id": "opaque", "response": "private answer"}]
    )
    assert graded["items"][0]["correct"] is True


def test_prepared_export_refuses_missing_grading_truth() -> None:
    worker = AccuracyWorker()
    worker._benchmark = "mmlu"
    worker._problems = [
        _Problem(
            problem_id="opaque",
            task="task",
            prompt="prompt",
            messages=[],
            generation={},
            ground_truth=None,
        )
    ]
    with pytest.raises(RuntimeError, match="grading truth"):
        worker.export_prepared(0, 1)


@pytest.mark.parametrize("prompt", [" \tleading and trailing\n\n", "\nbody\t "])
def test_prepared_import_preserves_prompt_bytes(prompt: str) -> None:
    worker = AccuracyWorker()
    worker._import_expected_count = 1
    worker.import_prepared_page(
        [
            {
                "problem": {
                    "problem_id": "opaque",
                    "task": "math",
                    "prompt": prompt,
                    "messages": [{"role": "user", "content": prompt}],
                    "generation": {"max_tokens": 1},
                },
                "ground_truth": "B",
            }
        ]
    )
    assert worker._problems[0].prompt == prompt
    assert worker._problems[0].messages == [{"role": "user", "content": prompt}]


@pytest.mark.parametrize("prompt", ["", " \t\n", None, 0, [], {}])
def test_prepared_import_refuses_invalid_prompt(prompt: Any) -> None:
    worker = AccuracyWorker()
    worker._import_expected_count = 1
    with pytest.raises(ValueError, match="prompt must be a non-empty string"):
        worker.import_prepared_page(
            [
                {
                    "problem": {
                        "problem_id": "opaque",
                        "task": "math",
                        "prompt": prompt,
                        "messages": [],
                        "generation": {},
                    },
                    "ground_truth": "B",
                }
            ]
        )
    assert worker._problems == []
    assert worker._by_id == {}


def test_locked_environment_mismatch_is_an_infrastructure_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_module, "_package_version", lambda _name: None)
    with pytest.raises(RuntimeError, match="does not match"):
        worker_module._verify_locked_environment()


@pytest.mark.asyncio
@pytest.mark.parametrize("previous", [logging.NOTSET, logging.CRITICAL + 10])
@pytest.mark.parametrize("outcome", [None, ValueError, asyncio.CancelledError])
async def test_private_grading_restores_logging_on_every_exit(
    monkeypatch: pytest.MonkeyPatch,
    previous: int,
    outcome: type[BaseException] | None,
) -> None:
    worker = AccuracyWorker()
    worker._benchmark = "fixture"
    problem = _Problem("opaque", "math", "prompt", [], {}, "private")
    worker._by_id = {"opaque": problem}

    async def grade(_problem: _Problem, _response: str) -> dict[str, Any]:
        assert logging.root.manager.disable == max(previous, logging.CRITICAL)
        if outcome is not None:
            raise outcome("private failure")
        return {"correct": False}

    monkeypatch.setattr(worker, "_grade_one", grade)
    saved = logging.root.manager.disable
    logging.disable(previous)
    try:
        items = [{"problem_id": "opaque", "response": "A"}]
        if outcome is None:
            await worker.grade_batch(items)
        else:
            with pytest.raises(outcome):
                await worker.grade_batch(items)
        assert logging.root.manager.disable == previous
    finally:
        logging.disable(saved)


@pytest.mark.asyncio
async def test_load_refuses_missing_grader_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_module, "_verify_locked_environment", lambda: None)
    worker = AccuracyWorker()
    monkeypatch.setattr(worker, "_load_inherited", AsyncMock())
    with pytest.raises(RuntimeError, match="no grader state for loaded benchmark"):
        await worker.load({"benchmark": "mmlu-pro", "config": {}})
    assert worker._benchmark is None
    with pytest.raises(RuntimeError, match="load must succeed"):
        worker.next_problems(0, 1)


@pytest.mark.asyncio
async def test_mmlu_pro_routes_through_inherited_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # MMLU-Pro is the custom TIGER-Lab benchmark (MMLUProBenchmark +
    # MMLUProGrader) loaded via the standard registration path, not a
    # lighteval special case. It routes through _load_inherited like any
    # other benchmark and accepts a grader override.
    monkeypatch.setattr(worker_module, "_verify_locked_environment", lambda: None)
    captured: list[tuple[str, str | None]] = []
    worker = AccuracyWorker()

    async def load_inherited(
        benchmark: str, _config: dict[str, Any], grader: str | None
    ) -> None:
        captured.append((benchmark, grader))
        worker._grader = SimpleNamespace()
        worker._problems = [
            _Problem(
                problem_id="opaque",
                task="math",
                prompt="prompt",
                messages=[{"role": "user", "content": "prompt"}],
                generation={
                    "max_tokens": 4000,
                    "temperature": 0.0,
                    "top_p": 1.0,
                },
                ground_truth="B",
            )
        ]
        worker._dataset_identity = {
            "provider": "fixture",
            "revision": "fixture-revision",
            "evaluation_splits": ["validation", "test"],
        }

    monkeypatch.setattr(worker, "_load_inherited", load_inherited)
    result = await worker.load({"benchmark": "mmlu-pro", "config": {}})
    assert captured == [("mmlu-pro", None)]
    assert result["problem_count"] == 1


@pytest.mark.asyncio
async def test_inherited_benchmark_routes_grader_override_to_python_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_module, "_verify_locked_environment", lambda: None)
    captured: list[tuple[str, str | None]] = []
    worker = AccuracyWorker()

    async def load_inherited(
        benchmark: str, _config: dict[str, Any], grader: str | None
    ) -> None:
        captured.append((benchmark, grader))
        worker._grader = SimpleNamespace()
        worker._problems = [
            _Problem(
                problem_id="opaque",
                task="task",
                prompt="prompt",
                messages=[{"role": "user", "content": "prompt"}],
                generation={
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "stop": [],
                },
                ground_truth="answer",
            )
        ]
        worker._dataset_identity = {
            "provider": "fixture",
            "revision": "fixture-revision",
            "evaluation_splits": ["test"],
        }

    monkeypatch.setattr(worker, "_load_inherited", load_inherited)
    result = await worker.load(
        {"benchmark": "mmlu", "config": {}, "grader": "exact_match"}
    )

    assert captured == [("mmlu", "exact_match")]
    assert result["problem_count"] == 1


def test_dynamic_subset_identity_is_explicit() -> None:
    registration = _Registration(
        benchmark_class="module:Benchmark",
        grader_class="module:Grader",
        dataset_repository="repo",
        dataset_revision="a" * 40,
        evaluation_splits=("test",),
    )
    assert worker_module._resolved_subset("mmlu", registration, ["math"]) == "math"
    assert (
        worker_module._resolved_subset("bigbench", registration, None)
        == "all canonical task subsets"
    )


@pytest.mark.asyncio
async def test_livecodebench_delegates_one_request_per_problem_and_reuses_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aiperf.accuracy.graders import code_execution

    def payload_to_cases(payload: dict[str, Any]) -> tuple[list[str], list[str], None]:
        count = int(payload["case_count"])
        return (
            [f"input-{index}" for index in range(count)],
            [f"output-{index}" for index in range(count)],
            None,
        )

    monkeypatch.setattr(code_execution, "_payload_to_test_cases", payload_to_cases)
    monkeypatch.setattr(
        code_execution,
        "_build_evaluation_sample",
        lambda inputs, _outputs, _fn_name: [{"input_output": f"{len(inputs)} cases"}],
    )

    def direct_pool_must_not_run(*_args: Any) -> tuple[dict[str, Any], Any]:
        raise AssertionError("native LCB called _run_codegen_metrics directly")

    monkeypatch.setattr(
        code_execution,
        "_run_codegen_metrics",
        direct_pool_must_not_run,
        raising=False,
    )
    # One request per problem: each response's aggregate pass@1 is that
    # problem's score (the pinned worker's _coerce_metrics drops the nested
    # detail map, so per-problem scores cannot travel inside one request).
    child = SimpleNamespace(
        grade_codegen=AsyncMock(
            side_effect=[
                {"pass@1": 0.0},
                {"pass@1": 1.0},
                {"pass@1": 1.0},
            ]
        ),
        aclose=AsyncMock(),
    )
    child_factory = MagicMock(return_value=child)
    monkeypatch.setattr(
        "aiperf.accuracy.graders._codegen_worker_client.CodegenGradingWorker",
        child_factory,
    )
    problems = [
        _Problem(
            problem_id=f"opaque-{index}",
            task="lcb",
            prompt="prompt",
            messages=[{"role": "user", "content": "prompt"}],
            generation={"max_tokens": 1},
            ground_truth=json.dumps({"case_count": case_count}),
        )
        for index, case_count in enumerate((2, 3, 4))
    ]
    accuracy_worker = AccuracyWorker()
    accuracy_worker._benchmark = "lcb-codegeneration"
    accuracy_worker._problems = problems
    accuracy_worker._by_id = {problem.problem_id: problem for problem in problems}
    accuracy_worker._grader = SimpleNamespace(extract_answer=lambda response: response)
    accuracy_worker._uses_lcb_batch_grader = True

    result = await accuracy_worker.grade_batch(
        [
            {"problem_id": "opaque-2", "response": "code-2"},
            {"problem_id": "opaque-1", "response": ""},
            {"problem_id": "opaque-0", "response": "code-0"},
        ]
    )
    second_result = await accuracy_worker.grade_batch(
        [{"problem_id": "opaque-0", "response": "code-0-again"}]
    )

    # The evaluator must spawn the supervisor entrypoint (one-shot
    # child-close FD ownership), never the pinned worker module's default cmd.
    child_factory.assert_called_once_with(worker_cmd=worker_command())
    # All requests in one grade_batch share a single deadline derived from the
    # combined case load: the worker grades them in one combined call, so no
    # response exists until the longest sibling finishes — a per-problem budget
    # would let a small problem's early timeout fault the shared worker and
    # fail every pending grade.
    assert child.grade_codegen.await_args_list == [
        call(
            [{"input_output": "4 cases"}],
            [["code-2"]],
            timeout=code_execution._derive_grade_timeout(6),
        ),
        call(
            [{"input_output": "2 cases"}],
            [["code-0"]],
            timeout=code_execution._derive_grade_timeout(6),
        ),
        call(
            [{"input_output": "2 cases"}],
            [["code-0-again"]],
            timeout=code_execution._derive_grade_timeout(2),
        ),
    ]
    assert [item["problem_id"] for item in result["items"]] == [
        "opaque-2",
        "opaque-1",
        "opaque-0",
    ]
    assert [item["correct"] for item in result["items"]] == [False, False, True]
    assert [item["unparsed"] for item in result["items"]] == [False, True, False]
    assert second_result["items"][0]["correct"] is True
    assert all("ground_truth" not in item for item in result["items"])


@pytest.mark.asyncio
async def test_livecodebench_codegen_worker_error_is_evaluator_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aiperf.accuracy.graders import code_execution

    monkeypatch.setattr(
        code_execution,
        "_payload_to_test_cases",
        lambda _payload: (["input"], ["output"], None),
    )
    monkeypatch.setattr(
        code_execution,
        "_build_evaluation_sample",
        lambda _inputs, _outputs, _fn_name: [{"input_output": "fixture"}],
    )
    child = SimpleNamespace(
        grade_codegen=AsyncMock(side_effect=CodegenWorkerError("sandbox died")),
        aclose=AsyncMock(),
    )
    monkeypatch.setattr(
        "aiperf.accuracy.graders._codegen_worker_client.CodegenGradingWorker",
        MagicMock(return_value=child),
    )
    problem = _Problem(
        problem_id="opaque",
        task="lcb",
        prompt="prompt",
        messages=[{"role": "user", "content": "prompt"}],
        generation={"max_tokens": 1},
        ground_truth="{}",
    )
    accuracy_worker = AccuracyWorker()
    accuracy_worker._benchmark = "lcb-codegeneration"
    accuracy_worker._problems = [problem]
    accuracy_worker._by_id = {problem.problem_id: problem}
    accuracy_worker._grader = SimpleNamespace(extract_answer=lambda response: response)
    accuracy_worker._uses_lcb_batch_grader = True

    with pytest.raises(
        RuntimeError,
        match="canonical LiveCodeBench grading worker failed: sandbox died",
    ) as caught:
        await accuracy_worker.grade_batch(
            [{"problem_id": "opaque", "response": "code"}]
        )

    assert isinstance(caught.value.__cause__, CodegenWorkerError)


@pytest.mark.asyncio
async def test_codegen_worker_close_is_idempotent() -> None:
    accuracy_worker = AccuracyWorker()
    close_child = SimpleNamespace(aclose=AsyncMock())
    accuracy_worker._codegen_worker = close_child

    await accuracy_worker.close()
    await accuracy_worker.close()

    close_child.aclose.assert_awaited_once_with()
    assert accuracy_worker._codegen_worker is None


@pytest.mark.asyncio
async def test_codegen_worker_is_closed_before_replacement_non_lcb_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accuracy_worker = AccuracyWorker()
    accuracy_worker._benchmark = "lcb-codegeneration"
    reload_child = SimpleNamespace(aclose=AsyncMock())
    accuracy_worker._codegen_worker = reload_child
    child_factory = MagicMock()
    monkeypatch.setattr(
        "aiperf.accuracy.graders._codegen_worker_client.CodegenGradingWorker",
        child_factory,
    )
    monkeypatch.setattr(worker_module, "_verify_locked_environment", lambda: None)

    async def load_inherited(
        _benchmark: str, _config: dict[str, Any], _grader: str | None
    ) -> None:
        accuracy_worker._grader = SimpleNamespace()
        accuracy_worker._problems = [
            _Problem(
                problem_id="opaque",
                task="fixture",
                prompt="prompt",
                messages=[{"role": "user", "content": "prompt"}],
                generation={"max_tokens": 1},
                ground_truth="answer",
            )
        ]
        accuracy_worker._dataset_identity = {
            "provider": "fixture",
            "revision": "fixture-revision",
            "evaluation_splits": ["test"],
        }

    monkeypatch.setattr(accuracy_worker, "_load_inherited", load_inherited)

    result = await accuracy_worker.load({"benchmark": "mmlu", "config": {}})

    assert result["benchmark"] == "mmlu"
    reload_child.aclose.assert_awaited_once_with()
    assert accuracy_worker._codegen_worker is None
    child_factory.assert_not_called()
