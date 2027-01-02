# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native graph scoping, nested allocator notices and bounded no-follow reads."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from tools import generate_cargo_notices as owner

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="Linux image notice builder"
)

WRAPPER_NOTICE = b"""Copyright 2019 Octavian Oncescu

Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
"""
NATIVE_NOTICE = b"""MIT License

Copyright (c) 2018-2025 Microsoft Corporation, Daan Leijen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


@pytest.fixture
def graph(tmp_path):
    workspace = tmp_path / "workspace"
    (workspace / "crates/mock-server").mkdir(parents=True)
    (workspace / "LICENSE").write_text("Workspace Apache-2.0 license text\n")
    cargo_home = tmp_path / "cargo"
    cache = cargo_home / "registry/src/index"
    wrapper = cache / "mimalloc-0.1.52"
    native = cache / "libmimalloc-sys-0.1.49"
    wrapper.mkdir(parents=True)
    (wrapper / "LICENSE.txt").write_bytes(WRAPPER_NOTICE)
    (native / "c_src/mimalloc/v3").mkdir(parents=True)
    (native / "LICENSE.txt").write_bytes(WRAPPER_NOTICE)
    (native / "c_src/mimalloc/v3/LICENSE").write_bytes(NATIVE_NOTICE)
    # Not in the binary build report: do not sweep every cached/dev package.
    unused = cache / "unused-dev-package-1.0.0"
    unused.mkdir()
    (unused / "LICENSE").write_text("unused development-only notice")
    messages = []
    for name, version, root, kind in [
        (
            "aiperf-mock-server",
            "0.14.0",
            workspace / "crates/mock-server",
            "bin",
        ),
        ("mimalloc", "0.1.52", wrapper, "lib"),
        ("libmimalloc-sys", "0.1.49", native, "lib"),
    ]:
        (root / "Cargo.toml").write_text(
            f'[package]\nname = "{name}"\nversion = "{version}"\n'
        )
        source = (
            "path+file://" + str(root)
            if kind == "bin"
            else "registry+https://github.com/rust-lang/crates.io-index"
        )
        messages.append(
            {
                "reason": "compiler-artifact",
                "package_id": f"{source}#{name}@{version}",
                "manifest_path": str(root / "Cargo.toml"),
                "target": {"kind": [kind]},
            }
        )
    messages.append({"reason": "build-finished", "success": True})
    report = b"\n".join(json.dumps(message).encode() for message in messages)
    return workspace, cargo_home, report, native


def test_bundles_distinct_complete_wrapper_and_native_texts_deterministically(
    graph, tmp_path
):
    workspace, cargo_home, report, _native = graph
    packages = owner.build_packages(report, workspace, cargo_home)
    one, two = tmp_path / "one", tmp_path / "two"
    index = owner.write_bundle(packages, one)
    owner.write_bundle(list(reversed(packages)), two)
    assert {p["name"] for p in index["packages"]} == {
        "aiperf-mock-server",
        "mimalloc",
        "libmimalloc-sys",
    }
    contents = {
        path.relative_to(one): path.read_bytes()
        for path in one.rglob("*")
        if path.is_file()
    }
    assert contents == {
        path.relative_to(two): path.read_bytes()
        for path in two.rglob("*")
        if path.is_file()
    }
    assert WRAPPER_NOTICE in contents.values()
    assert NATIVE_NOTICE in contents.values()
    assert any(
        path.as_posix().endswith("c_src/mimalloc/v3/LICENSE") for path in contents
    )
    assert not any(b"unused development-only" in data for data in contents.values())
    assert str(tmp_path).encode() not in (one / "index.json").read_bytes()
    for package in index["packages"]:
        for notice in package["files"]:
            data = (one / notice["path"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == notice["sha256"]
            assert len(data) == notice["bytes"]


@pytest.mark.parametrize(
    "suffix", [b"", b'\n{"reason":"build-finished","success":false}']
)
def test_requires_successful_terminal_build_message(graph, suffix):
    workspace, cargo_home, report, _native = graph
    if not suffix:
        report = report.rsplit(b"\n", 1)[0]
    with pytest.raises(ValueError, match="successful build-finished"):
        owner.build_packages(report + suffix, workspace, cargo_home)


def test_requires_native_binary_artifact(graph):
    workspace, cargo_home, report, _native = graph
    with pytest.raises(ValueError, match="native mock binary"):
        owner.build_packages(report.replace(b'"bin"', b'"lib"'), workspace, cargo_home)


def test_rejects_source_outside_cargo_home(graph, tmp_path):
    workspace, _cargo_home, report, _native = graph
    with pytest.raises(ValueError, match="allowed source root"):
        owner.build_packages(report, workspace, tmp_path / "different-cache")


def test_rejects_symlink_notice_without_partial_output(graph, tmp_path):
    workspace, cargo_home, report, native = graph
    outside = tmp_path / "outside"
    outside.write_text("must not disclose")
    (native / "NOTICE").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink notice"):
        owner.write_bundle(
            owner.build_packages(report, workspace, cargo_home), tmp_path / "bundle"
        )
    assert not (tmp_path / "bundle").exists()


def test_rejects_oversized_notice(graph, tmp_path, monkeypatch):
    workspace, cargo_home, report, _native = graph
    monkeypatch.setattr(owner, "MAX_FILE_BYTES", 10)
    with pytest.raises(ValueError, match="Oversized"):
        owner.write_bundle(
            owner.build_packages(report, workspace, cargo_home), tmp_path / "bundle"
        )


@pytest.mark.parametrize("limit", ["MAX_BUNDLE_BYTES", "MAX_ENTRIES"])
def test_enforces_aggregate_scan_bounds(graph, tmp_path, monkeypatch, limit):
    workspace, cargo_home, report, _native = graph
    monkeypatch.setattr(owner, limit, 1)
    with pytest.raises(ValueError, match="limit"):
        owner.write_bundle(
            owner.build_packages(report, workspace, cargo_home), tmp_path / "bundle"
        )


def test_includes_custom_declared_license_file(graph, tmp_path):
    workspace, cargo_home, report, native = graph
    with (native / "Cargo.toml").open("a") as manifest:
        manifest.write('license-file = "docs/custom-terms.txt"\n')
    (native / "docs").mkdir()
    (native / "docs/custom-terms.txt").write_text("Complete custom permission text")
    output = tmp_path / "bundle"
    owner.write_bundle(owner.build_packages(report, workspace, cargo_home), output)
    assert any(
        path.read_text() == "Complete custom permission text"
        for path in output.rglob("custom-terms.txt")
    )


def test_rejects_declared_license_file_escape(graph, tmp_path):
    workspace, cargo_home, report, native = graph
    with (native / "Cargo.toml").open("a") as manifest:
        manifest.write('license-file = "../outside.txt"\n')
    with pytest.raises(ValueError, match="escapes"):
        owner.write_bundle(
            owner.build_packages(report, workspace, cargo_home), tmp_path / "bundle"
        )


def test_refuses_to_overwrite_output(graph, tmp_path):
    workspace, cargo_home, report, _native = graph
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep"
    sentinel.write_text("unrelated")
    with pytest.raises(FileExistsError):
        owner.write_bundle(owner.build_packages(report, workspace, cargo_home), output)
    assert sentinel.read_text() == "unrelated"


@pytest.mark.parametrize("tamper", [None, "metadata", "content", "path"])
def test_supplements_are_revision_hash_and_path_bound(
    graph, tmp_path, tamper, monkeypatch
):
    workspace, cargo_home, report, native = graph
    vcs = b'{"git":{"sha1":"0123456789012345678901234567890123456789"}}'
    (native / ".cargo_vcs_info.json").write_bytes(vcs)
    supplements = tmp_path / "supplements"
    supplements.mkdir()
    (supplements / "LICENSE.notice").write_bytes(NATIVE_NOTICE)
    record = {
        "revision": json.loads(vcs)["git"]["sha1"],
        "vcs_info_sha256": hashlib.sha256(vcs).hexdigest(),
        "files": [
            {
                "path": "LICENSE.notice",
                "upstream_path": "LICENSE",
                "sha256": hashlib.sha256(NATIVE_NOTICE).hexdigest(),
                "bytes": len(NATIVE_NOTICE),
            }
        ],
    }
    if tamper == "metadata":
        record["vcs_info_sha256"] = "0" * 64
    elif tamper == "content":
        (supplements / "LICENSE.notice").write_bytes(b"changed")
    elif tamper == "path":
        record["files"][0]["path"] = "../outside"
    (supplements / "index.json").write_text(
        json.dumps({"libmimalloc-sys@0.1.49": record})
    )
    packages = owner.build_packages(report, workspace, cargo_home)
    output = tmp_path / "bundle"
    if tamper is not None:
        with pytest.raises(ValueError):
            owner.write_bundle(packages, output, supplements)
        assert not output.exists()
    else:
        # Exercise the CLI's relative --supplements spelling as in Docker.
        monkeypatch.chdir(tmp_path)
        index = owner.write_bundle(packages, output, Path("supplements"))
        entry = next(p for p in index["packages"] if p["name"] == "libmimalloc-sys")
        assert entry["supplement_provenance"] == record
        assert any(
            (output / f["path"]).read_bytes() == NATIVE_NOTICE for f in entry["files"]
        )


def test_checked_in_supplements_preserve_full_text_hashes():
    root = Path(__file__).resolve().parents[3] / "tools/cargo_notices"
    records = json.loads((root / "index.json").read_text())
    # The locked mock graph carries eleven revision-bound supplements, including
    # jmespath and both tiktoken-rs releases. Every notice retains complete text.
    assert len(records) == 11
    for record in records.values():
        for notice in record["files"]:
            text = owner.read_relative(root, Path(notice["path"]))
            assert hashlib.sha256(text).hexdigest() == notice["sha256"]
            assert len(text) == notice["bytes"]
            assert record["revision"] in notice["source_url"]


def _cargo(workspace: Path, *args: str) -> str:
    return subprocess.run(
        ["cargo", *args, "--locked", "--manifest-path", str(workspace / "Cargo.toml")],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _mock_server_graph_report(workspace: Path) -> bytes:
    """Synthesize the image's build report from the locked host dependency graph.

    ``cargo tree -p aiperf-mock-server -e normal,build`` resolves features for
    that package alone, as the Dockerfile's ``cargo build --bin
    aiperf-mock-server`` does, so a locked dependency whose registry package
    ships no notice text fails here instead of in the Kubernetes image build.
    """
    host = next(
        line.split(":", 1)[1].strip()
        for line in subprocess.run(
            ["rustc", "-vV"], check=True, capture_output=True, text=True
        ).stdout.splitlines()
        if line.startswith("host:")
    )
    tree = _cargo(
        workspace,
        "tree",
        "-p",
        "aiperf-mock-server",
        "-e",
        "normal,build",
        "--target",
        host,
        "--prefix",
        "none",
        "-f",
        "{p}",
    )
    selected = set()
    for line in tree.splitlines():
        name, version = line.split()[:2]
        selected.add((name, version.removeprefix("v")))
    metadata = json.loads(_cargo(workspace, "metadata", "--format-version", "1"))
    messages = []
    for package in metadata["packages"]:
        if (package["name"], package["version"]) not in selected:
            continue
        manifest = Path(package["manifest_path"])
        source = package["source"] or "path+file://" + str(manifest.parent)
        messages.append(
            {
                "reason": "compiler-artifact",
                "package_id": f"{source}#{package['name']}@{package['version']}",
                "manifest_path": str(manifest),
                "target": {
                    "kind": [
                        "bin" if package["name"] == "aiperf-mock-server" else "lib"
                    ]
                },
            }
        )
    assert len(messages) == len(selected)
    messages.append({"reason": "build-finished", "success": True})
    return b"\n".join(json.dumps(message).encode() for message in messages)


@pytest.mark.skipif(
    shutil.which("cargo") is None or shutil.which("rustc") is None,
    reason="needs the Rust toolchain that resolves the locked mock-server graph",
)
def test_locked_mock_server_graph_has_complete_notices(tmp_path):
    workspace = Path(__file__).resolve().parents[3]
    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")).resolve(
        strict=True
    )
    packages = owner.build_packages(
        _mock_server_graph_report(workspace), workspace, cargo_home
    )
    index = owner.write_bundle(
        packages, tmp_path / "notices", workspace / "tools/cargo_notices"
    )
    bundled = {(p["name"], p["version"]) for p in index["packages"]}
    # The three frontend-crates packages ship no licence files of their own, so
    # each must reach the bundle through its checked-in supplement and carry that
    # supplement's recorded upstream revision — not a branch head.
    for name, version, revision in [
        ("dynamo-tokenizers", "4.1.1", "7c7ca9c320ad27fb895351cd7c4b4e8f4f6333c1"),
        ("dynamo-protocols", "10.0.0", "89445f0d6cb272c142668ed8b819320fd722da91"),
        ("async-openai", "0.42.3", "23ec44ca7c0955f23a3bdfb32bd815202d05d6e9"),
    ]:
        assert (name, version) in bundled, f"{name} {version} missing from the bundle"
        entry = next(
            p
            for p in index["packages"]
            if p["name"] == name and p["version"] == version
        )
        assert entry["supplement_provenance"]["revision"] == revision, name
    # Every checked-in supplement must still name a package in the locked graph.
    _assert_supplements_belong_to_lock(workspace)


def _assert_supplements_belong_to_lock(workspace):
    records = json.loads((workspace / "tools/cargo_notices/index.json").read_text())
    locked = {
        (package["name"], package["version"])
        for package in tomllib.loads((workspace / "Cargo.lock").read_text())["package"]
    }
    assert {(r["name"], r["version"]) for r in records.values()} <= locked


def test_checked_in_supplements_belong_to_lock_without_resolving_cargo():
    _assert_supplements_belong_to_lock(Path(__file__).resolve().parents[3])


def test_checked_in_notice_files_are_all_indexed():
    root = Path(__file__).resolve().parents[3] / "tools/cargo_notices"
    records = json.loads((root / "index.json").read_text())
    assert {p.relative_to(root).as_posix() for p in root.rglob("*.notice")} == {
        notice["path"] for record in records.values() for notice in record["files"]
    }


@pytest.mark.parametrize(
    "name,version,revision,path_in_vcs,licenses",
    [
        (
            "asn1-rs-impl",
            "0.2.0",
            "a20e5f7319c896737ad0f2557037817b91ad854f",
            "impl",
            {
                "LICENSE-APACHE": "a60eea817514531668d7e00765731449fe14d059d3249e0bc93b36de45f759f2",
                "LICENSE-MIT": "a5c61b93b6ee1d104af9920cf020ff3c7efe818e31fe562c72261847a728f513",
            },
        ),
        (
            "jmespath",
            "0.4.0",
            "0f56e2ade884fb3c6ca2d62464ca2422af36f30b",
            "jmespath",
            {
                "LICENSE": "cd95412b5d74ab5770e5496c977d7b907fcb6b037126d464e74052c3dc61b60b",
            },
        ),
    ],
)
def test_missing_registry_notices_have_exact_source_supplements(
    tmp_path, name, version, revision, path_in_vcs, licenses
):
    """Use the published VCS metadata bytes, without Cargo or a registry cache."""
    root = Path(__file__).resolve().parents[3] / "tools/cargo_notices"
    records = json.loads((root / "index.json").read_text())
    # Match Cargo's actual .cargo_vcs_info.json formatting (no final newline).
    vcs = json.dumps(
        {"git": {"sha1": revision}, "path_in_vcs": path_in_vcs}, indent=2
    ).encode()
    (tmp_path / ".cargo_vcs_info.json").write_bytes(vcs)
    package = {
        "name": name,
        "version": version,
        "source": "registry+https://github.com/rust-lang/crates.io-index",
        "root": tmp_path,
    }
    notices, provenance = owner.supplement_notices(package, root, records)
    assert provenance["revision"] == revision
    assert provenance["path_in_vcs"] == path_in_vcs
    assert {
        p.removeprefix("_supplement/"): hashlib.sha256(data).hexdigest()
        for p, data in notices.items()
    } == licenses
    assert all(f["sha256"] == f["upstream_sha256"] for f in provenance["files"])
    # The supplements must not become a permissive fallback for another release.
    assert owner.supplement_notices({**package, "version": "0.0.0"}, root, records) == (
        {},
        {},
    )
