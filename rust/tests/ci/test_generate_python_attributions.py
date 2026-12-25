# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/generate_python_attributions.py."""

import csv
import importlib.util
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

_TOOL = (
    Path(__file__).resolve().parents[2] / "tools" / "generate_python_attributions.py"
)
_spec = importlib.util.spec_from_file_location("generate_python_attributions", _TOOL)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
resolve = _mod._resolve_license

_REVIEWED_MIT_TEXT = (
    "MIT License\n\nCopyright (c) 2020 Acme\n\nPermission is hereby granted"
)
_REVIEWED = {_mod._text_sha256(_REVIEWED_MIT_TEXT): "MIT"}


def _sources(
    classifier: str = "UNKNOWN", metadata: str = "UNKNOWN", expression: str = "UNKNOWN"
) -> dict[str, str]:
    """One package's pip-licenses --from=all source fields."""
    return {
        "License-Classifier": classifier,
        "License-Metadata": metadata,
        "License-Expression": expression,
    }


@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        # A PEP 639 expression is authoritative, as in pip-licenses itself.
        (_sources("MIT License", "x\ny", "Apache-2.0 OR MIT"), "Apache-2.0 OR MIT"),
        # Classifiers and one-line metadata are each mapped to SPDX.
        (_sources("MIT License"), "MIT"),
        (_sources(metadata="BSD"), "BSD-3-Clause"),
        (_sources("MIT License; Apache Software License"), "Apache-2.0 AND MIT"),
        (_sources("MIT License", "MIT"), "MIT"),
        (_sources("DFSG approved; MIT License"), "MIT"),
        # An unmapped value is kept, so it fails validation.
        (
            _sources("BSD License", "Zope Public License"),
            "BSD-3-Clause AND Zope Public License",
        ),
        # accelerate: a bare "Apache" stays unmapped (covered by an exception).
        (_sources("Apache Software License", "Apache"), "Apache AND Apache-2.0"),
        # python-dateutil: "Dual License" drops only beside two real licenses.
        (
            _sources("Apache Software License; BSD License", "Dual License"),
            "Apache-2.0 AND BSD-3-Clause",
        ),
        (_sources("MIT License", "Dual License"), "Dual License AND MIT"),
        # Nothing at all resolves to UNKNOWN.
        (_sources(), "UNKNOWN"),
        ({}, "UNKNOWN"),
        # A reviewed text adds its reviewed SPDX value beside the classifiers.
        (_sources("BSD License", _REVIEWED_MIT_TEXT), "BSD-3-Clause AND MIT"),
        (_sources(metadata=_REVIEWED_MIT_TEXT), "MIT"),
    ],
)
def test_resolve_license(sources: dict[str, str], expected: str) -> None:
    assert resolve(sources, _REVIEWED) == (expected, None)


@pytest.mark.parametrize(
    "metadata",
    [
        # A text is never read for names, whatever its first line says, so
        # none of these can pass on the strength of the MIT classifier.
        "GNU GENERAL PUBLIC LICENSE\n Version 3, 29 June 2007",
        "Copyright (C) 2020 Foo\n\nThis program is free software under the GNU GPL v3.",
        "foolib\n=====\nLicensed under the GNU General Public License v3.",
        "Business Source License 1.1\n\nParameters\nLicensor: Foo",
        "MIT License\nbut with an extra field-of-use restriction",
        # A reviewed text with one changed character is a new, unreviewed text.
        _REVIEWED_MIT_TEXT + ".",
    ],
)
def test_unreviewed_license_text_is_reported(metadata: str) -> None:
    spdx, unreviewed = resolve(_sources("MIT License", metadata), _REVIEWED)
    assert spdx == "MIT"
    assert unreviewed == _mod._text_sha256(metadata)


def test_text_sha256_ignores_surrounding_whitespace_and_crlf() -> None:
    digest = _mod._text_sha256(_REVIEWED_MIT_TEXT)
    assert _mod._text_sha256(f"\n  {_REVIEWED_MIT_TEXT}\n\n") == digest
    assert _mod._text_sha256(_REVIEWED_MIT_TEXT.replace("\n", "\r\n")) == digest
    assert re.fullmatch(r"[0-9a-f]{64}", digest)


def _config() -> dict:
    return tomllib.loads((_TOOL.parent / "licenses.toml").read_text())


def test_reviewed_license_texts_are_well_formed() -> None:
    config = _config()
    allow = set(config["licenses"]["allow"])
    entries = config["reviewed_license_texts"]
    digests = [e["sha256"] for e in entries]
    assert len(digests) == len(set(digests))
    for entry in entries:
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), entry
        assert entry["reason"].strip(), entry
        assert set(_mod._extract_spdx_ids(entry["spdx"])) <= allow, entry


def test_accelerate_bare_apache_is_covered_by_an_exception() -> None:
    accelerate = [
        e
        for e in _config()["exceptions"]
        if e.get("type") == "python" and e["name"] == "accelerate"
    ]
    assert [e["spdx"] for e in accelerate] == ["Apache-2.0"]


@pytest.mark.parametrize(
    ("reported", "configured"),
    [
        # pip-licenses 6 reports chardet 6.0.0.post1 as "6.0.0post1".
        ("6.0.0post1", "6.0.0.post1"),
        ("6.0.0.post1", "6.0.0.post1"),
        ("2.0.0rc1", "2.0.0.rc1"),
        ("1.2.3", "1.2.3"),
    ],
)
def test_version_key_matches_pip_licenses_form(reported: str, configured: str) -> None:
    assert _mod._version_key(reported) == _mod._version_key(configured)


def test_version_key_keeps_distinct_releases_apart() -> None:
    assert _mod._version_key("6.0.0post1") != _mod._version_key("6.0.0.post2")
    assert _mod._version_key("1.2.3") != _mod._version_key("1.2.30")


# --- end to end: the CLI the Dockerfile runs ---------------------------------

_TOML = """\
[licenses]
allow = ["MIT", "BSD-3-Clause"]
deny = ["GPL-3.0-only"]
"""


def _run(
    tmp_path: Path, packages: list[dict], toml: str
) -> subprocess.CompletedProcess:
    """Run the generator on a default run and a --from=all run of `packages`."""
    default = [
        {
            "Name": p["Name"],
            "Version": p["Version"],
            "License": "ignored: the joined default-run string",
            "LicenseText": f"{p['Name']} license file",
            "LicensePath": f"/v/{p['Name']}-{p['Version']}.dist-info/licenses/LICENSE",
            "URL": "UNKNOWN",
        }
        for p in packages
    ]
    sources = [p for p in packages if not p.get("missing_from_sources")]
    (tmp_path / "licenses.json").write_text(json.dumps(default))
    (tmp_path / "sources.json").write_text(json.dumps(sources))
    (tmp_path / "licenses.toml").write_text(toml)
    return subprocess.run(
        [
            sys.executable,
            str(_TOOL),
            str(tmp_path / "licenses.json"),
            str(tmp_path / "sources.json"),
            str(tmp_path / "out.md"),
            str(tmp_path / "out.csv"),
            str(tmp_path / "licenses.toml"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def _pkg(name: str, **sources: str) -> dict:
    return {"Name": name, "Version": "1.0", **_sources(**sources)}


_GPL_TEXT = (
    "Copyright (C) 2020 Foo\n\nLicensed under the GNU General Public License v3."
)


def test_cli_fails_unreviewed_text_and_passes_once_reviewed(tmp_path: Path) -> None:
    packages = [
        _pkg("plain", classifier="MIT License"),
        _pkg("texty", classifier="MIT License", metadata=_GPL_TEXT),
    ]
    failed = _run(tmp_path, packages, _TOML)
    digest = _mod._text_sha256(_GPL_TEXT)
    assert failed.returncode == 1
    assert (
        f"TEXT     texty (1.0): License metadata is unreviewed license text (sha256 {digest})"
        in failed.stderr
    )
    assert "plain" not in failed.stderr
    assert not (tmp_path / "out.csv").exists()

    reviewed = (
        _TOML
        + f'\n[[reviewed_license_texts]]\nsha256 = "{digest}"\nspdx = "BSD-3-Clause"\nreason = "test"\n'
    )
    passed = _run(tmp_path, packages, reviewed)
    assert passed.returncode == 0, passed.stderr
    with (tmp_path / "out.csv").open() as f:
        rows = {r["name"]: r["spdx_license"] for r in csv.DictReader(f)}
    assert rows == {"plain": "MIT", "texty": "BSD-3-Clause AND MIT"}
    md = (tmp_path / "out.md").read_text()
    assert "texty license file" in md and "`licenses/LICENSE`" in md


def test_cli_fails_denied_and_unknown_and_missing_sources(tmp_path: Path) -> None:
    packages = [
        _pkg("gpl", classifier="GNU General Public License v3 (GPLv3)"),
        _pkg("zope", classifier="BSD License", metadata="Zope Public License"),
        {**_pkg("ghost", classifier="MIT License"), "missing_from_sources": True},
    ]
    result = _run(tmp_path, packages, _TOML)
    assert result.returncode == 1
    assert "DENIED   gpl (1.0): GPL-3.0-only" in result.stderr
    assert (
        "UNKNOWN  zope (1.0): 'Zope Public License' not in allow list" in result.stderr
    )
    assert "UNKNOWN  ghost (1.0): 'UNKNOWN' not in allow list" in result.stderr
