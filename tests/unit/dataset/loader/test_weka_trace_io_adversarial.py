# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adversarial I/O and filesystem tests for WekaTraceLoader."""

import gzip
import os
import re
from pathlib import Path

import orjson
import pytest

from aiperf.dataset import json_parse
from aiperf.dataset.loader.weka_trace import WekaTraceLoader

_VALID = {
    "id": "t1",
    "models": ["m"],
    "block_size": 64,
    "hash_id_scope": "local",
    "requests": [{"t": 0.0, "type": "n", "model": "m", "in": 10, "out": 1}],
}


def _mk_user_config(**overrides):
    from tests.unit.dataset.loader.conftest import make_weka_run

    overrides.setdefault("model_names", ["m"])
    overrides.setdefault("tokenizer_name", "t")
    return make_weka_run(**overrides)


@pytest.mark.parametrize("operation", ["probe", "load"])
@pytest.mark.parametrize("content", ["valid", "invalid-json", "invalid-schema"])
def test_large_document_isolated_parse_preserves_weka_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    content: str,
) -> None:
    document = orjson.dumps(_VALID if content != "invalid-schema" else {"id": "t1"})
    if content == "invalid-json":
        document += b" trailing"
    source = b" " * (json_parse._INLINE_CHARS + 1) + document
    path = tmp_path / "trace.json"
    path.write_bytes(source)
    started: list[Path] = []
    original = json_parse._start_parser

    def start(path: str, is_text: bool) -> json_parse._Parser:
        parser = original(path, is_text)
        started.append(Path(path).parent)
        return parser

    monkeypatch.setattr(json_parse, "_start_parser", start)
    if operation == "probe":
        assert WekaTraceLoader.can_load(filename=path) is (content == "valid")
    else:
        loader = WekaTraceLoader(filename=str(path), run=_mk_user_config())
        if content == "valid":
            assert loader.load_dataset()["t1"][0].id == "t1"
        else:
            message = (
                "invalid JSON" if content == "invalid-json" else "Weka trace schema"
            )
            with pytest.raises(
                ValueError, match=f"{re.escape(str(path))}: .*{message}"
            ):
                loader.load_dataset()
    assert len(started) == 1
    assert not started[0].exists()


# File-content attacks


def test_can_load_zero_byte_file_returns_false(tmp_path: Path):
    """A zero-byte .json file isn't valid JSON; can_load swallows the decode error and returns False rather than raising."""
    p = tmp_path / "empty.json"
    p.write_bytes(b"")
    assert WekaTraceLoader.can_load(filename=p) is False


def test_can_load_json_null_returns_false(tmp_path: Path):
    """`null` parses as JSON but isn't a dict; can_load rejects non-dict top-level values."""
    p = tmp_path / "null.json"
    p.write_bytes(b"null")
    assert WekaTraceLoader.can_load(filename=p) is False


def test_can_load_json_array_returns_false(tmp_path: Path):
    """A top-level array parses as JSON but Weka traces are dicts; reject."""
    p = tmp_path / "arr.json"
    p.write_bytes(b"[]")
    assert WekaTraceLoader.can_load(filename=p) is False


def test_can_load_json_trailing_garbage_returns_false(tmp_path: Path):
    """orjson rejects trailing garbage after a valid object; can_load returns False rather than raising."""
    p = tmp_path / "garbage.json"
    p.write_bytes(b'{"id":"t"} garbage')
    assert WekaTraceLoader.can_load(filename=p) is False


def test_can_load_json_with_bom_returns_false(tmp_path: Path):
    """UTF-8 BOM prefixes aren't stripped by orjson; a BOM-prefixed valid trace is rejected rather than parsed."""
    p = tmp_path / "bom.json"
    p.write_bytes(b"\xef\xbb\xbf" + orjson.dumps(_VALID))
    assert WekaTraceLoader.can_load(filename=p) is False


def test_can_load_utf16_encoded_file_returns_false(tmp_path: Path):
    """UTF-16 (with BOM) encoded bytes are not valid UTF-8 JSON; reject."""
    p = tmp_path / "utf16.json"
    p.write_bytes(orjson.dumps(_VALID).decode("utf-8").encode("utf-16"))
    assert WekaTraceLoader.can_load(filename=p) is False


def test_can_load_gzipped_bytes_with_json_extension_returns_false(tmp_path: Path):
    """Gzipped payload masquerading as .json: orjson can't decode raw gzip bytes, so can_load returns False."""
    p = tmp_path / "gz.json"
    p.write_bytes(gzip.compress(orjson.dumps(_VALID)))
    assert WekaTraceLoader.can_load(filename=p) is False


def test_can_load_concatenated_json_objects_returns_false(tmp_path: Path):
    """NDJSON / concatenated objects aren't valid single JSON documents; orjson rejects them and can_load returns False."""
    p = tmp_path / "cat.json"
    p.write_bytes(orjson.dumps(_VALID) + orjson.dumps(_VALID))
    assert WekaTraceLoader.can_load(filename=p) is False


# Filesystem attacks


def test_can_load_uppercase_json_extension_rejected(tmp_path: Path):
    """`_probe_file` checks the suffix case-sensitively, so `trace.JSON` is rejected even if its contents would validate."""
    p = tmp_path / "trace.JSON"
    p.write_bytes(orjson.dumps(_VALID))
    assert WekaTraceLoader.can_load(filename=p) is False


def test_can_load_nonexistent_path_returns_false():
    """A path that doesn't exist is neither file nor dir; can_load returns False without raising."""
    assert WekaTraceLoader.can_load(filename="/does/not/exist_xyz.json") is False


def test_can_load_path_that_is_neither_file_nor_dir_returns_false():
    """/dev/null is a character device, neither a regular file nor a dir; can_load returns False."""
    assert WekaTraceLoader.can_load(filename="/dev/null") is False


def test_can_load_broken_symlink_returns_false(tmp_path: Path):
    """A dangling symlink resolves to a missing target; can_load returns False rather than raising."""
    link = tmp_path / "link.json"
    os.symlink(tmp_path / "missing.json", link)
    assert WekaTraceLoader.can_load(filename=link) is False


# Directory-mode attacks


def test_can_load_directory_single_probe_invalid_returns_false(tmp_path: Path):
    """Directory detection is single-probe, not an exhaustive scan: an alphabetically-first invalid JSON returns False even if valid files follow."""
    # After the sorted-glob fix, "a_bad.json" is deterministically probed
    # before "b_good.json" on all filesystems.
    (tmp_path / "a_bad.json").write_bytes(b"{}")
    (tmp_path / "b_good.json").write_bytes(orjson.dumps(_VALID))
    assert WekaTraceLoader.can_load(filename=tmp_path) is False


def test_can_load_directory_single_probe_valid_first_returns_true(tmp_path: Path):
    """Inverse of single_probe_invalid: an alphabetically-first valid JSON returns True even if later files are invalid."""
    (tmp_path / "a_good.json").write_bytes(orjson.dumps(_VALID))
    (tmp_path / "b_bad.json").write_bytes(b"{}")
    assert WekaTraceLoader.can_load(filename=tmp_path) is True


def test_load_dataset_duplicate_id_across_files_raises(tmp_path: Path):
    """Two files sharing a trace id in one directory must raise, since ids form the dict key and silent overwrite would lose data."""
    (tmp_path / "a.json").write_bytes(orjson.dumps(_VALID))
    (tmp_path / "b.json").write_bytes(orjson.dumps(_VALID))
    loader = WekaTraceLoader(filename=str(tmp_path), run=_mk_user_config())
    with pytest.raises(ValueError, match="Duplicate trace id 't1'"):
        loader.load_dataset()


def test_load_dataset_ignores_non_json_siblings(tmp_path: Path):
    """Directory enumeration uses a `*.json` glob, so sibling README/txt files are ignored and only the valid trace is returned."""
    (tmp_path / "trace.json").write_bytes(orjson.dumps(_VALID))
    (tmp_path / "readme.txt").write_bytes(b"hello")
    loader = WekaTraceLoader(filename=str(tmp_path), run=_mk_user_config())
    data = loader.load_dataset()
    assert set(data.keys()) == {"t1"}


def test_load_dataset_does_not_recurse_into_subdirs(tmp_path: Path):
    """The `*.json` glob is non-recursive; JSON files in subdirectories are ignored so nested fixtures can't smuggle extra traces."""
    (tmp_path / "a.json").write_bytes(orjson.dumps(_VALID))
    sub = tmp_path / "sub"
    sub.mkdir()
    other = dict(_VALID)
    other["id"] = "t2"
    (sub / "b.json").write_bytes(orjson.dumps(other))
    loader = WekaTraceLoader(filename=str(tmp_path), run=_mk_user_config())
    data = loader.load_dataset()
    assert set(data.keys()) == {"t1"}
