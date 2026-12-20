#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture trace-hash scalar and wire goldens from a designated Python oracle.

Run outside both source checkouts with an immutable native fixture input and an
oracle checkout that includes ai-dynamo/aiperf#1703 word-start alignment. The
output directory must not exist; capture never overwrites an earlier attempt.
The oracle's test mock server and real profile CLI produce the raw wire bodies.
Scalar blocks use the oracle's hash RNG and corpus sampler with the fixture's
abstract separator id.

Origin binding is exact, not containment-based. The native fixture inputs are
read only from the Git blob at the native checkout's HEAD, and the working-tree
bytes must equal that blob; untracked, ignored, missing, outside-tree,
symlink-escaped, and content-divergent inputs fail closed. The oracle import
surface is byte-compared against the pinned revision, bytecode caches under it
(including external cache prefixes) are refused because they execute ahead of
verified source, and every imported module origin must be a tracked,
byte-verified `.py` of the pin rather than merely a path inside the checkout.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import importlib
import json
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path, PurePosixPath

if __package__:
    from .repo_layout import NATIVE_DIR
else:
    from repo_layout import NATIVE_DIR

ORACLE_REVISION = "05d388f740ce"
# The oracle import surface this capture exposes: both checkout directories are
# placed on the subprocess `PYTHONPATH` and the in-process `sys.path`, so every
# tracked Python file beneath them is bound, not only the packages we import.
ORACLE_SOURCE_ROOTS = ("src", "tests")
ORACLE_IMPORTED_MODULES = {
    "aiperf": "src/aiperf",
    "aiperf.common.hash_id_random_generator": "src/aiperf",
    "aiperf.common.tokenizer": "src/aiperf",
    "aiperf.dataset.generator.prompt": "src/aiperf",
}
ORACLE_WIRE_MODULES = {
    "aiperf": "src/aiperf",
    "aiperf_mock_server": "tests/aiperf_mock_server",
    "zmq": "tests/zmq",
}
NATIVE_FIXTURE_DIRECTORY = "contracts/dataset/v1"
NATIVE_FIXTURE_NAMES = (
    "trace_hash_scalar_goldens.json",
    "trace_hash_wire_goldens.json",
)
MAX_FIXTURE_BYTES = 16 * 1024 * 1024
MAX_SOURCE_BYTES = 16 * 1024 * 1024
MAX_SOURCE_TOTAL_BYTES = 256 * 1024 * 1024
MAX_GIT_OUTPUT_BYTES = 16 * 1024 * 1024
GIT_TIMEOUT_SECONDS = 120
ORIGIN_SENTINEL = "AIPERF_TRACE_HASH_ORIGIN"
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def git_output(root: Path, arguments: list[str], limit: int, operation: str) -> bytes:
    """Run one fixed-argument Git read with bounded stdout and wall clock.

    The deadline covers the blocking stdout drain, not only ``wait``: a child
    that produces neither EOF nor the byte limit must not hang the capture.
    ``--no-replace-objects`` keeps a replacement ref from rewriting the pinned
    tree while HEAD and ``git status`` still name the original commit.
    """
    try:
        process = subprocess.Popen(
            ["git", "--no-replace-objects", "-C", str(root), *arguments],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except OSError as error:
        raise RuntimeError(f"{operation}: {error}") from error
    assert process.stdout is not None
    chunks: list[bytes] = []
    errors: list[Exception] = []

    def drain() -> None:
        try:
            chunks.append(process.stdout.read(limit + 1))
        except Exception as error:  # noqa: BLE001 - re-raised after the join
            errors.append(error)

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        returncode = process.wait(timeout=GIT_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        reader.join(timeout=5)
        if chunks and len(chunks[0]) > limit:
            raise RuntimeError(f"{operation}: output exceeds its size limit") from None
        raise RuntimeError(f"{operation}: git timed out") from None
    reader.join(timeout=5)
    if reader.is_alive():
        process.kill()
        process.wait()
        raise RuntimeError(f"{operation}: git output reader did not finish")
    if errors:
        raise RuntimeError(
            f"{operation}: could not read git output: {errors[0]}"
        ) from errors[0]
    output = chunks[0] if chunks else b""
    if len(output) > limit:
        raise RuntimeError(f"{operation}: output exceeds its size limit")
    if returncode != 0:
        raise RuntimeError(f"{operation}: git exited with status {returncode}")
    return output


def relative_parts(relative: str) -> tuple[str, ...]:
    """Reject absolute, parent-traversing, and separator-ambiguous input paths."""
    if not relative or "\0" in relative or "\\" in relative:
        raise RuntimeError(f"unsafe input path: {relative!r}")
    path = PurePosixPath(relative)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise RuntimeError(f"unsafe input path: {relative!r}")
    return path.parts


def read_regular_no_follow(root: Path, relative: str, limit: int) -> bytes:
    """Read one bounded regular file without following any symlink component."""
    parts = relative_parts(relative)
    try:
        directory = os.open(root, os.O_RDONLY | _DIRECTORY | _NOFOLLOW)
    except OSError as error:
        raise RuntimeError(
            f"cannot open input root without following symlinks: {root}"
        ) from error
    try:
        for part in parts[:-1]:
            try:
                child = os.open(
                    part,
                    os.O_RDONLY | _DIRECTORY | _NOFOLLOW,
                    dir_fd=directory,
                )
            except OSError as error:
                raise RuntimeError(
                    f"input path traverses a missing or symlinked directory: {relative}"
                ) from error
            os.close(directory)
            directory = child
        try:
            descriptor = os.open(
                parts[-1],
                os.O_RDONLY | _NOFOLLOW | _NONBLOCK,
                dir_fd=directory,
            )
        except OSError as error:
            raise RuntimeError(
                f"cannot open input without following symlinks: {relative}"
            ) from error
    finally:
        os.close(directory)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError(f"input is not a regular file: {relative}")
        if info.st_size > limit:
            raise RuntimeError(f"input exceeds its size limit: {relative}")
        chunks = []
        remaining = info.st_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 1024 * 1024))
            if not chunk:
                raise RuntimeError(f"input truncated while reading: {relative}")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            raise RuntimeError(f"input grew while reading: {relative}")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def tracked_entry(root: Path, revision: str, relative: str) -> tuple[str, str, int]:
    """Resolve one regular stage-0 path to its object id and declared size."""
    relative_parts(relative)
    listed = git_output(
        root,
        ["ls-tree", "-l", "-z", revision, "--", relative],
        64 * 1024,
        f"could not read tracked entry for {relative}",
    )
    entries = [entry for entry in listed.split(b"\0") if entry]
    if len(entries) != 1:
        raise RuntimeError(f"input must be tracked at {revision}: {relative}")
    try:
        metadata, raw_path = entries[0].split(b"\t", maxsplit=1)
        mode, kind, raw_object_id, raw_size = metadata.split(b" ", maxsplit=3)
        indexed_path = raw_path.decode("utf-8")
        object_id = raw_object_id.decode("ascii")
    except (ValueError, UnicodeDecodeError):
        raise RuntimeError(
            f"tracked entry has malformed metadata: {relative}"
        ) from None
    if (
        indexed_path != relative
        or kind != b"blob"
        or mode not in {b"100644", b"100755"}
        or re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", object_id) is None
    ):
        raise RuntimeError(
            f"input must be a regular tracked file at {revision}: {relative}"
        )
    try:
        size_text = raw_size.decode("ascii").strip()
        size = int(size_text)
    except (UnicodeDecodeError, ValueError):
        raise RuntimeError(f"tracked entry has invalid size: {relative}") from None
    if str(size) != size_text or size < 0:
        raise RuntimeError(f"tracked entry has invalid size: {relative}")
    return mode.decode("ascii"), object_id, size


def read_tracked_bytes(root: Path, revision: str, relative: str, limit: int) -> bytes:
    """Read an input only when it is the exact tracked blob at `revision`."""
    _, object_id, size = tracked_entry(root, revision, relative)
    if size > limit:
        raise RuntimeError(f"tracked input exceeds its size limit: {relative}")
    blob = git_output(
        root,
        ["cat-file", "blob", object_id],
        limit,
        f"could not read tracked blob for {relative}",
    )
    if len(blob) != size:
        raise RuntimeError(f"tracked blob size changed while reading: {relative}")
    on_disk = read_regular_no_follow(root, relative, limit)
    if on_disk != blob:
        raise RuntimeError(
            f"input differs from the tracked blob at {revision}: {relative}"
        )
    return blob


def read_tracked_json(root: Path, revision: str, relative: str) -> dict:
    """Parse a native fixture that is tracked and byte-identical at `revision`."""
    raw = read_tracked_bytes(root, revision, relative, MAX_FIXTURE_BYTES)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"tracked input is not valid UTF-8 JSON: {relative}: {error}"
        ) from error


def verify_native_checkout(root: Path) -> str:
    """Require the native worktree root and return its pinned commit id.

    The native root is either the worktree root itself or the repository's
    native tree (``rust/``) directly beneath it; any other subdirectory is
    refused. Tracked paths are read relative to it either way.
    """
    inside = git_output(
        root,
        ["rev-parse", "--is-inside-work-tree"],
        16,
        "could not inspect native worktree",
    )
    if inside.decode("ascii", "replace").strip() != "true":
        raise RuntimeError(f"native root is not a Git worktree: {root}")
    prefix = git_output(
        root,
        ["rev-parse", "--show-prefix"],
        4096,
        "could not inspect native worktree",
    )
    if prefix.decode("utf-8", "replace").strip() not in ("", f"{NATIVE_DIR}/"):
        raise RuntimeError(f"native root must be the worktree root: {root}")
    revision = (
        git_output(
            root,
            ["rev-parse", "--verify", "HEAD^{commit}"],
            128,
            "could not resolve native revision",
        )
        .decode("ascii", "replace")
        .strip()
    )
    if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision) is None:
        raise RuntimeError(f"native revision is not a commit id: {revision!r}")
    return revision


def reject_bytecode_caches(oracle: Path) -> None:
    """Refuse ignored bytecode caches that execute ahead of verified source."""
    caches = []
    for root in ORACLE_SOURCE_ROOTS:
        base = oracle / root
        if base.is_dir():
            caches.extend(
                sorted(str(path.relative_to(oracle)) for path in base.rglob("*.pyc"))
            )
    if caches:
        raise RuntimeError(
            "oracle import tree contains bytecode caches (invisible to git, "
            "executed ahead of verified source): " + ", ".join(caches[:5])
        )


def oracle_source_entry(raw: bytes, root: str) -> tuple[str, str, int] | None:
    """Parse one inventory record, keeping only regular tracked `.py` sources."""
    try:
        metadata, raw_path = raw.split(b"\t", maxsplit=1)
        mode, kind, raw_object_id, raw_size = metadata.split(b" ", maxsplit=3)
        source_path = raw_path.decode("utf-8")
        object_id = raw_object_id.decode("ascii")
    except (ValueError, UnicodeDecodeError):
        raise RuntimeError(
            f"oracle inventory has malformed metadata under {root}"
        ) from None
    if (
        kind != b"blob"
        or mode not in {b"100644", b"100755"}
        or re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", object_id) is None
    ):
        raise RuntimeError(f"oracle entry is not a regular tracked file: {source_path}")
    if not source_path.endswith(".py"):
        return None
    try:
        size_text = raw_size.decode("ascii").strip()
        size = int(size_text)
    except (UnicodeDecodeError, ValueError):
        raise RuntimeError(f"oracle source has invalid size: {source_path}") from None
    if str(size) != size_text or size < 0:
        raise RuntimeError(f"oracle source has invalid size: {source_path}")
    return source_path, object_id, size


def verify_oracle_entry(
    oracle: Path, source_path: str, object_id: str, size: int
) -> str:
    """Byte-compare one tracked oracle source against its pinned blob."""
    if size > MAX_SOURCE_BYTES:
        raise RuntimeError(f"oracle source exceeds its size limit: {source_path}")
    blob = git_output(
        oracle,
        ["cat-file", "blob", object_id],
        MAX_SOURCE_BYTES,
        f"could not read tracked blob for {source_path}",
    )
    if len(blob) != size:
        raise RuntimeError(
            f"tracked oracle blob size changed while reading: {source_path}"
        )
    on_disk = read_regular_no_follow(oracle, source_path, MAX_SOURCE_BYTES)
    if on_disk != blob:
        raise RuntimeError(f"oracle source differs from the pinned blob: {source_path}")
    return hashlib.sha256(on_disk).hexdigest()


def verify_oracle_source(oracle: Path) -> tuple[str, dict[str, str]]:
    """Bind every oracle import-surface source to its blob at the pinned revision."""
    revision = (
        git_output(
            oracle,
            ["rev-parse", "HEAD"],
            128,
            "could not resolve oracle revision",
        )
        .decode("ascii", "replace")
        .strip()
    )
    if not revision.startswith(ORACLE_REVISION):
        raise RuntimeError(
            f"oracle must be at pinned word-start revision {ORACLE_REVISION}, "
            f"got {revision}"
        )
    reject_bytecode_caches(oracle)
    status = git_output(
        oracle,
        [
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--ignored=matching",
            "--",
            *ORACLE_SOURCE_ROOTS,
        ],
        MAX_GIT_OUTPUT_BYTES,
        "could not inspect oracle status",
    )
    if status:
        raise RuntimeError(
            "oracle import tree must be clean at the pinned revision "
            "(modified, untracked, or ignored files fail closed)"
        )
    manifest: dict[str, str] = {}
    total = 0
    for root in ORACLE_SOURCE_ROOTS:
        listed = git_output(
            oracle,
            ["ls-tree", "-r", "-l", "-z", revision, "--", root],
            MAX_GIT_OUTPUT_BYTES,
            f"could not read tracked {root} inventory",
        )
        for raw in listed.split(b"\0"):
            if not raw:
                continue
            entry = oracle_source_entry(raw, root)
            if entry is None:
                continue
            source_path, object_id, size = entry
            total += size
            if total > MAX_SOURCE_TOTAL_BYTES:
                raise RuntimeError(
                    "oracle source inventory exceeds its total size limit"
                )
            manifest[source_path] = verify_oracle_entry(
                oracle, source_path, object_id, size
            )
    if not manifest:
        raise RuntimeError(
            f"oracle has no tracked Python sources under {ORACLE_SOURCE_ROOTS}"
        )
    return revision, manifest


def require_tracked_origin(
    oracle: Path,
    module: str,
    origin: Path | None,
    manifest: dict[str, str],
    allowed_root: str,
) -> None:
    """Fail closed unless a module origin is a tracked, byte-verified pin source.

    Git membership plus content equality, not directory containment: an
    untracked, bytecode, symlinked, missing, outside-tree, or content-diverging
    origin is rejected even when it sits inside the oracle checkout. Membership
    is lexical and the read walks the original components without following
    symlinks, so a symlinked ancestor cannot launder an outside path into the
    tree. The origin must also live under the module's expected import root, so
    a tracked file in the other exposed root cannot shadow it.
    """
    if origin is None:
        raise RuntimeError(
            f"module {module} has no origin file (synthetic or namespace module "
            "rejected)"
        )
    if any(part == ".." for part in origin.parts):
        raise RuntimeError(
            f"module {module} origin contains a parent traversal: {origin}"
        )
    if origin.is_symlink():
        raise RuntimeError(f"module {module} origin is a symlink: {origin}")
    try:
        origin.lstat()
    except OSError as error:
        raise RuntimeError(f"module {module} origin is missing: {origin}") from error
    absolute = Path(os.path.abspath(origin))
    if absolute.suffix != ".py":
        raise RuntimeError(
            f"module {module} origin is not a source file (bytecode or synthetic "
            f"origin rejected): {absolute}"
        )
    try:
        relative = absolute.relative_to(oracle).as_posix()
    except ValueError:
        raise RuntimeError(
            f"module {module} not loaded from pinned oracle: {absolute}"
        ) from None
    if relative != allowed_root and not relative.startswith(f"{allowed_root}/"):
        raise RuntimeError(
            f"module {module} origin is outside its expected import root "
            f"{allowed_root}: {relative}"
        )
    expected = manifest.get(relative)
    if expected is None:
        raise RuntimeError(
            f"module {module} origin is not a tracked file at the pin: {relative}"
        )
    actual = hashlib.sha256(
        read_regular_no_follow(oracle, relative, MAX_SOURCE_BYTES)
    ).hexdigest()
    if actual != expected:
        raise RuntimeError(
            f"module {module} origin content differs from the pinned blob: {relative}"
        )


def verify_oracle_imports(
    oracle: Path, manifest: dict[str, str], modules: dict[str, str]
) -> None:
    """Import each oracle module and require a tracked, byte-verified origin.

    A `sys.pycache_prefix` (from `-X pycache_prefix` or `PYTHONPYCACHEPREFIX`)
    relocates caches outside the swept trees; Python still reports the verified
    `.py` as `__file__` while executing the external cache. Disable the prefix
    before importing so only the tracked source is compiled.
    """
    sys.dont_write_bytecode = True
    sys.pycache_prefix = None
    for name, allowed_root in modules.items():
        module = importlib.import_module(name)
        origin = getattr(module, "__file__", None)
        require_tracked_origin(
            oracle,
            name,
            Path(origin) if isinstance(origin, str) else None,
            manifest,
            allowed_root,
        )


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def capture_tokenizer_word_starts() -> dict:
    from aiperf.common.tokenizer import Tokenizer
    from transformers import PreTrainedTokenizerFast

    tiktoken = Tokenizer.from_pretrained("o200k_base")
    o200k_ids = tiktoken.word_start_token_ids
    if not o200k_ids:
        raise RuntimeError("oracle o200k word-start set is empty")

    def one_token(text: str) -> int:
        ids = tiktoken.encode(text)
        if len(ids) != 1:
            raise RuntimeError(f"expected one o200k token for {text!r}, got {ids}")
        return ids[0]

    o200k = {
        "count": len(o200k_ids),
        "sha256": hashlib.sha256(canonical_bytes(sorted(o200k_ids))).hexdigest(),
        "space_the": one_token(" the"),
        "bare_the": one_token("the"),
        "space_whitespace": one_token("  "),
        "space_newline": one_token(" \n"),
    }
    if o200k["bare_the"] in o200k_ids:
        raise RuntimeError("bare tiktoken token unexpectedly begins a word")
    for key in ("space_the", "space_whitespace", "space_newline"):
        if o200k[key] not in o200k_ids:
            raise RuntimeError(f"o200k space-byte control {key} is not a word start")

    pieces = [
        "<unk>",
        "▁word",
        "word",
        "▁▁",
        "▁",
        "▁\n",
        "Ġword",
        "Ġ",
        "ĠĊ",
        "Ġĉ",
        " word",
        " ",
        "▁▁word",
        "ĠĠword",
    ]
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": 0,
                "content": "<unk>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "▁",
            "add_prefix_space": True,
            "split": True,
            "str_rep": "▁",
        },
        "post_processor": None,
        "decoder": {
            "type": "Metaspace",
            "replacement": "▁",
            "add_prefix_space": True,
            "split": True,
            "str_rep": "▁",
        },
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "byte_fallback": False,
            "vocab": [[piece, -1.0] for piece in pieces],
        },
    }
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "tokenizer.json"
        path.write_text(json.dumps(tokenizer_json), encoding="utf-8")
        backend = PreTrainedTokenizerFast(tokenizer_file=str(path))
        huggingface = Tokenizer()
        huggingface._tokenizer = backend
        huggingface_ids = huggingface.word_start_token_ids

    included = {1, 6, 10}
    excluded = set(range(len(pieces))) - included - {0, 2}
    if huggingface_ids != included:
        raise RuntimeError(
            f"unexpected oracle Hugging Face word starts: {huggingface_ids}"
        )
    return {
        "o200k": o200k,
        "huggingface": {
            "tokenizer_json": tokenizer_json,
            "ids": sorted(huggingface_ids),
            "included_ids": sorted(included),
            "excluded_ids": sorted(excluded),
        },
    }


def capture_scalar(source: dict) -> dict:
    from aiperf.common.hash_id_random_generator import HashIdRandomGenerator
    from aiperf.dataset.generator.prompt import sample_tokens_from_corpus

    corpus = list(range(1000))
    separator = 9999
    hash_rng = HashIdRandomGenerator(source["corpus_child_seed"], _internal=True)
    captured = copy.deepcopy(source)
    captured["oracle"] = ORACLE_REVISION

    def scoped_blocks(trace_id: str, operations: list[dict]) -> list[list[int]]:
        hash_rng.set_trace_id(trace_id)
        cache: dict[int, list[int]] = {}
        results = []
        for operation in operations:
            ids = operation["hash_ids"]
            if not ids:
                results.append(operation["tokens"])
                continue
            block_size = operation["block_size"]
            hashed_token_count = min(operation["num_tokens"], len(ids) * block_size)
            tokens: list[int] = []
            for index, hash_id in enumerate(ids):
                size = min(block_size, hashed_token_count - index * block_size)
                if hash_id not in cache:
                    hash_rng.reseed_for_hash_id(hash_id)
                    cache[hash_id] = sample_tokens_from_corpus(
                        corpus, size, hash_rng, separator
                    )
                if len(cache[hash_id]) != size:
                    raise ValueError("fixture reuses a hash id at two sizes")
                tokens.extend(cache[hash_id])
            # Uncached tail draws are independent of hash-id scoping. Retain the original
            # oracle tail while recomputing every hash-scoped block above.
            tokens.extend(operation["tokens"][len(tokens) :])
            results.append(tokens)
        return results

    operations = captured["operations"]
    for operation, tokens in zip(
        operations, scoped_blocks("fixture-a", operations), strict=True
    ):
        operation["tokens"] = tokens
    other = {
        "num_tokens": 16,
        "hash_ids": [8],
        "block_size": 16,
        "tokens": captured["other_file_tokens"],
    }
    captured["other_file_tokens"] = scoped_blocks("fixture-b", [other])[0]

    # Keep every pre-word-start operation above on the no-word-start None path. Add a
    # separate oracle capture whose only word start is five positions after the
    # actual draw, with an independently captured no-alignment control.
    trace_id = "fixture-word-start"
    hash_id = 8
    probe_rng = HashIdRandomGenerator(source["corpus_child_seed"], _internal=True)
    probe_rng.set_trace_id(trace_id)
    probe_rng.reseed_for_hash_id(hash_id)
    drawn_start = probe_rng.randrange(len(corpus))
    aligned_start = (drawn_start + 5) % len(corpus)
    word_starts = {corpus[aligned_start]}

    def draw_word_start(aligned: bool) -> list[int]:
        rng = HashIdRandomGenerator(source["corpus_child_seed"], _internal=True)
        rng.set_trace_id(trace_id)
        rng.reseed_for_hash_id(hash_id)
        return sample_tokens_from_corpus(
            corpus,
            16,
            rng,
            separator,
            word_starts=word_starts if aligned else None,
        )

    tokens = draw_word_start(aligned=True)
    un_aligned_tokens = draw_word_start(aligned=False)
    if aligned_start == drawn_start or tokens == un_aligned_tokens:
        raise RuntimeError("scalar fixture did not force a mid-word draw")
    captured["word_start_case"] = {
        "trace_id": trace_id,
        "num_tokens": 16,
        "hash_id": hash_id,
        "block_size": 16,
        "drawn_start": drawn_start,
        "aligned_start": aligned_start,
        "word_starts": sorted(word_starts),
        "tokens": tokens,
        "un_aligned_tokens": un_aligned_tokens,
    }
    captured["tokenizer_word_starts"] = capture_tokenizer_word_starts()
    return captured


def wait_for_health(process: subprocess.Popen, url: str, log_path: Path) -> None:
    for _ in range(100):
        if process.poll() is not None:
            raise RuntimeError(f"mock server exited early; see {log_path}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"mock server did not become healthy; see {log_path}")


def run_capture_command(
    args: list[str],
    log_path: Path,
    timeout: int = 180,
    *,
    env: dict[str, str] | None = None,
) -> None:
    completed = subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )
    with log_path.open("x", encoding="utf-8") as stream:
        stream.write(completed.stdout)
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed with exit {completed.returncode}: {log_path}"
        )


def raw_records(artifact_dir: Path) -> list[dict]:
    paths = list(artifact_dir.rglob("profile_export_raw.jsonl"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one raw export under {artifact_dir}, got {paths}")
    with paths[0].open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def source_rows(case: dict, input_path: Path) -> list[dict]:
    if case["format"] == "baseten_trace":
        import pyarrow.parquet as pq

        return pq.read_table(input_path).to_pylist()
    return [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def probe_origins(log_path: Path, modules: tuple[str, ...]) -> list[Path]:
    """Parse an import probe's sentinel-prefixed module origins."""
    origins = [
        line.split(" ", 1)[1].strip()
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.startswith(f"{ORIGIN_SENTINEL} ")
    ]
    if len(origins) != len(modules):
        raise RuntimeError(
            f"import probe reported {len(origins)} origins for "
            f"{len(modules)} modules: {log_path}"
        )
    return [Path(origin) for origin in origins]


def capture_environment(oracle: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Build the sanitized mock-server and profile subprocess environments.

    `PYTHONPYCACHEPREFIX` would let a subprocess execute an external cache while
    its `__file__` still names the verified source, so it is removed. Bytecode
    writing is disabled; reads stay inside the swept import trees.
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(oracle / "src"), str(oracle / "tests")])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONSAFEPATH"] = "1"
    env.pop("PYTHONPYCACHEPREFIX", None)
    env["AIPERF_SERVER_METRICS_COLLECTION_FLUSH_PERIOD"] = "0"
    profile_env = env.copy()
    # The mock server's tests/zmq double must not shadow real PyZMQ in profile.
    profile_env["PYTHONPATH"] = str(oracle / "src")
    return env, profile_env


def capture_wire(
    source: dict, oracle: Path, output_dir: Path, manifest: dict[str, str]
) -> dict:
    captured = copy.deepcopy(source)
    captured["oracle_revision"] = ORACLE_REVISION
    server_log = output_dir / "mock-server.log"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env, profile_env = capture_environment(oracle)
    import_log = output_dir / "oracle-import.log"
    run_capture_command(
        [
            sys.executable,
            "-c",
            "import aiperf; import zmq.asyncio; "
            f"print({ORIGIN_SENTINEL!r}, aiperf.__file__)",
        ],
        import_log,
        env=profile_env,
    )
    (imported,) = probe_origins(import_log, ("aiperf",))
    require_tracked_origin(
        oracle, "aiperf", imported, manifest, ORACLE_WIRE_MODULES["aiperf"]
    )

    server_import_log = output_dir / "mock-server-import.log"
    run_capture_command(
        [
            sys.executable,
            "-c",
            "import aiperf_mock_server, zmq; "
            f"print({ORIGIN_SENTINEL!r}, aiperf_mock_server.__file__); "
            f"print({ORIGIN_SENTINEL!r}, zmq.__file__)",
        ],
        server_import_log,
        env=env,
    )
    for module, origin in zip(
        ("aiperf_mock_server", "zmq"),
        probe_origins(server_import_log, ("aiperf_mock_server", "zmq")),
        strict=True,
    ):
        require_tracked_origin(
            oracle, module, origin, manifest, ORACLE_WIRE_MODULES[module]
        )
    with server_log.open("x", encoding="utf-8") as log:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "aiperf_mock_server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
                "--fast",
                "--no-tokenizer",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    try:
        wait_for_health(server, url, server_log)
        for case in captured["cases"]:
            name = case["name"]
            case_dir = output_dir / "cases" / name
            case_dir.mkdir(parents=True)
            input_path = case_dir / case["filename"]
            input_path.write_bytes(base64.b64decode(case["bytes_base64"]))
            artifact_dir = case_dir / "artifacts"
            expected = case["expected"]
            run_capture_command(
                [
                    sys.executable,
                    "-m",
                    "aiperf",
                    "profile",
                    "--model",
                    "mock-model",
                    "--url",
                    url,
                    "--endpoint-type",
                    "chat",
                    "--input-file",
                    str(input_path),
                    "--custom-dataset-type",
                    case["format"],
                    "--isl-block-size",
                    "16",
                    "--request-count",
                    str(len(expected)),
                    "--workers-max",
                    "1",
                    "--dataset-sampling-strategy",
                    "sequential",
                    "--random-seed",
                    str(source["seed"]),
                    "--tokenizer",
                    "builtin",
                    "--export-level",
                    "raw",
                    "--no-gpu-telemetry",
                    "--no-server-metrics",
                    "--no-auto-plot",
                    "--ui",
                    "none",
                    "--artifact-dir",
                    str(artifact_dir),
                ],
                output_dir / f"{name}.profile.log",
                env=profile_env,
            )
            records = raw_records(artifact_dir)
            sources = source_rows(case, input_path)
            if len(records) != len(expected) or len(sources) != len(expected):
                raise RuntimeError(
                    f"{name}: expected {len(expected)} source/result rows, "
                    f"got {len(sources)} sources and {len(records)} records"
                )
            records.sort(
                key=lambda record: record["metadata"]["session_num"],
            )
            session_nums = [record["metadata"]["session_num"] for record in records]
            if len(set(session_nums)) != len(session_nums):
                raise RuntimeError(
                    f"{name}: duplicate raw session_num values: {session_nums}"
                )
            if session_nums != list(range(len(expected))):
                raise RuntimeError(
                    f"{name}: raw session_num values must be the zero-based "
                    f"source/dispatch indices, got {session_nums}"
                )
            for session_num, (record, old_expected) in enumerate(
                zip(records, expected, strict=True)
            ):
                if record.get("error") is not None:
                    raise RuntimeError(f"{name}: raw record failed: {record['error']}")
                payload = record["payload"]
                old_expected["body"] = payload
                old_expected["body_bytes"] = json.dumps(payload, separators=(",", ":"))
                old_expected["delay_ms"] = sources[session_num].get("delay")
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait(timeout=10)
    return captured


def canonical_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def verify_capture_preservation(
    source_scalar: dict, scalar: dict, source_wire: dict, wire: dict
) -> None:
    legacy_scalar = {
        key: value
        for key, value in source_scalar.items()
        if key not in {"oracle", "word_start_case", "tokenizer_word_starts"}
    }
    captured_operations = scalar["operations"]
    if len(captured_operations) != len(legacy_scalar["operations"]):
        raise RuntimeError("the preserved scalar operation count changed")
    for index, (source_operation, captured_operation) in enumerate(
        zip(legacy_scalar["operations"], captured_operations, strict=True)
    ):
        hash_count = min(
            source_operation["num_tokens"],
            len(source_operation["hash_ids"]) * source_operation["block_size"],
        )
        if (
            captured_operation["tokens"][:hash_count]
            != source_operation["tokens"][:hash_count]
        ):
            raise RuntimeError(f"preserved scalar hash window {index} changed")
    if scalar["other_file_tokens"] != source_scalar["other_file_tokens"]:
        raise RuntimeError("the other-file scalar hash window changed")

    for case_index, (source_case, captured_case) in enumerate(
        zip(source_wire["cases"], wire["cases"], strict=True)
    ):
        source_expected = source_case["expected"]
        captured_expected = captured_case["expected"]
        if len(captured_expected) != len(source_expected):
            raise RuntimeError(f"preserved wire case {case_index} row count changed")
        for row_index, (source_row, captured_row) in enumerate(
            zip(source_expected, captured_expected, strict=True)
        ):
            if (
                captured_row["body"] != source_row["body"]
                or captured_row["body_bytes"] != source_row["body_bytes"]
            ):
                raise RuntimeError(
                    f"preserved wire body changed at case {case_index}, row {row_index}"
                )

    case = scalar["word_start_case"]
    if case["aligned_start"] == case["drawn_start"]:
        raise RuntimeError("scalar capture did not move the drawn position")
    if case["tokens"] == case["un_aligned_tokens"]:
        raise RuntimeError("scalar word-starts did not change the oracle bytes")
    tokenizer_sets = scalar["tokenizer_word_starts"]
    huggingface = tokenizer_sets["huggingface"]
    if huggingface["ids"] != huggingface["included_ids"]:
        raise RuntimeError("oracle Hugging Face word-start set mismatch")
    if set(huggingface["ids"]) & set(huggingface["excluded_ids"]):
        raise RuntimeError("whitespace-only Hugging Face piece became a word start")

    legacy_wire = source_wire["cases"]
    scalar_digest = hashlib.sha256(canonical_bytes(legacy_scalar)).hexdigest()
    wire_digest = hashlib.sha256(canonical_bytes(legacy_wire)).hexdigest()
    print(f"scalar_legacy_operations={len(legacy_scalar['operations'])}")
    print(f"scalar_legacy_sha256={scalar_digest}")
    print(f"wire_legacy_cases={len(legacy_wire)}")
    print(
        f"wire_legacy_expected_rows={sum(len(case['expected']) for case in legacy_wire)}"
    )
    print(f"wire_legacy_sha256={wire_digest}")
    print(f"scalar_word_start_drawn={case['drawn_start']}")
    print(f"scalar_word_start_aligned={case['aligned_start']}")
    print(
        f"scalar_word_start_tokens={json.dumps(case['tokens'], separators=(',', ':'))}"
    )
    print(
        "scalar_no_alignment_tokens="
        f"{json.dumps(case['un_aligned_tokens'], separators=(',', ':'))}"
    )
    print(f"o200k_word_start_count={tokenizer_sets['o200k']['count']}")
    print(f"o200k_word_start_sha256={tokenizer_sets['o200k']['sha256']}")
    print(f"huggingface_word_start_ids={huggingface['ids']}")
    print(f"huggingface_excluded_ids={huggingface['excluded_ids']}")
    print(f"o200k_space_whitespace={tokenizer_sets['o200k']['space_whitespace']}")
    print(f"o200k_space_newline={tokenizer_sets['o200k']['space_newline']}")


def main() -> None:
    # The oracle checkout is an immutable input: never write bytecode into it.
    sys.dont_write_bytecode = True
    sys.pycache_prefix = None
    args = parse_args()
    oracle = args.oracle.resolve()
    native_root = args.native_root.resolve()
    if args.output_dir.exists():
        raise RuntimeError(f"output directory must not exist: {args.output_dir}")
    native_revision = verify_native_checkout(native_root)
    fixture_directory = PurePosixPath(NATIVE_FIXTURE_DIRECTORY)
    source_scalar = read_tracked_json(
        native_root, native_revision, str(fixture_directory / NATIVE_FIXTURE_NAMES[0])
    )
    source_wire = read_tracked_json(
        native_root, native_revision, str(fixture_directory / NATIVE_FIXTURE_NAMES[1])
    )
    oracle_revision, manifest = verify_oracle_source(oracle)
    sys.path.insert(0, str(oracle / "src"))
    sys.path.insert(0, str(oracle / "tests"))
    verify_oracle_imports(oracle, manifest, ORACLE_IMPORTED_MODULES)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    scalar = capture_scalar(source_scalar)
    wire = capture_wire(
        source_wire,
        oracle,
        args.output_dir,
        manifest,
    )
    verify_capture_preservation(source_scalar, scalar, source_wire, wire)
    write_json(args.output_dir / "trace_hash_scalar_goldens.json", scalar)
    write_json(args.output_dir / "trace_hash_wire_goldens.json", wire)
    print(f"native_revision={native_revision}")
    print(f"oracle_revision={oracle_revision}")
    for name in ("scalar", "wire"):
        payload = json.dumps(
            scalar if name == "scalar" else wire,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        print(f"{name}_sha256={hashlib.sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main()
