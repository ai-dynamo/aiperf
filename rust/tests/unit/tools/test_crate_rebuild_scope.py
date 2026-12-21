# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused tests for ``tools/crate_rebuild_scope.py``.

No case invokes Cargo: the workspace graph comes from fixture ``cargo
metadata`` documents, source sets from fixture ``compiler-artifact`` messages
and dep-info files, and the dynamic path runs against a stub runner.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import crate_rebuild_scope as scope

CARGO_STDERR = """\
   Compiling serde v1.0.200
       Fresh libc v0.2.150
   Compiling aiperf-core v0.16.0-dev.0 (/w/crates/core)
   Compiling aiperf-core v0.16.0-dev.0 (/w/crates/core)
       Fresh aiperf-macros v0.16.0-dev.0 (/w/crates/macros)
   Compiling aiperf-engine v0.16.0-dev.0 (/w/crates/engine)
    Finished `dev` profile in 41.2s
"""
H1, H2, H3 = "a" * 16, "b" * 16, "c" * 16
# Dynamic mode's lock is POSIX flock and its abort path is a delivered
# SIGTERM/SIGINT; Windows has neither (`os.kill` there terminates the process).
posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX signals and flock"
)


# -- cargo output ----------------------------------------------------------


def test_parse_cargo_output_dedupes_and_keeps_order() -> None:
    parsed = scope.parse_cargo_output(CARGO_STDERR)
    assert parsed == ["serde", "aiperf-core", "aiperf-engine"]


def test_parse_cargo_output_ignores_running_lines() -> None:
    parsed = scope.parse_cargo_output("     Running `rustc --crate-name x`\n")
    assert parsed == []


def test_dep_info_sources_handles_escaped_spaces_and_rule_markers() -> None:
    text = (
        "/t/debug/deps/foo-1.d: /w/src/lib.rs /w/src/with\\ space.rs\n\n"
        "/w/src/lib.rs:\n"
    )
    assert scope.dep_info_sources(text) == ["/w/src/lib.rs", "/w/src/with space.rs"]
    assert scope.dep_info_sources("") == []


# -- inline cfg(test) lexing ------------------------------------------------


def count(text: str) -> tuple[int, int]:
    return scope.count_source(text)


def test_cfg_test_module_is_split_from_production() -> None:
    text = (
        "//! docs\n// comment\n\nfn a() {\n    1\n}\n"
        "#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n"
        '    fn t() { assert_eq!(a(), "}"); }\n}\nfn b() {}\n'
    )
    assert count(text) == (4, 6)


def test_a_trailing_raw_identifier_prefix_does_not_crash_the_lexer() -> None:
    assert [t.text for t in scope.tokenize("fn r#type() {}\nr#")][-2:] == ["r", "#"]
    assert "r#type" in [t.text for t in scope.tokenize("fn r#type() {}")]


@pytest.mark.parametrize(
    ("cfg", "is_test"),
    [
        ("test", True),
        ("all(test, unix)", True),
        ("all(unix, test)", True),
        ('all(unix, all(feature = "x", test))', True),
        ('any(test, feature = "x")', False),
        ("not(test)", False),
        ("all(unix, not(test))", False),
        ("all(not(test), unix)", False),
        ('all(feature = "test", unix)', False),
        ("unix", False),
    ],
)
def test_cfg_all_requiring_test_marks_an_inline_test_module(
    cfg: str, is_test: bool
) -> None:
    text = f"fn p() {{}}\n#[cfg({cfg})]\nmod m {{\n    fn t() {{}}\n}}\n"
    assert count(text) == ((1, 4) if is_test else (5, 0))


def test_macro_input_is_not_scanned_for_test_modules() -> None:
    text = "const S: &str = stringify!(#[cfg(test)] mod example { fn f() {} });\n"
    assert count(text) == (1, 0)
    # A real test module after a macro call is still found.
    after = "m!{ x }\n#[cfg(test)]\nmod tests {\n    fn t() {}\n}\n"
    assert count(after) == (1, 4)


def test_expression_block_files_do_not_accept_items() -> None:
    for text in ("const {\n    1\n}\n", "unsafe { f() }\n", "async move { 1 }\n"):
        assert not scope.analyze_source(text).accepts_items, text
    for text in ("const N: u8 = 1;\n", "unsafe fn f() {}\n", "async fn f() {}\n"):
        assert scope.analyze_source(text).accepts_items, text


def test_inner_attributes_do_not_start_a_test_module_range() -> None:
    text = (
        "fn p() {}\n#![allow(dead_code)]\n#[cfg(test)]\nmod tests {\n    fn t() {}\n}\n"
    )
    assert scope.count_source(text) == (2, 4)


def test_braces_in_strings_chars_and_comments_are_ignored() -> None:
    text = (
        "#[cfg(test)]\nmod t {\n"
        "    const S: &str = \"}}\";\n    const C: char = '}';\n"
        "    // }\n    /* } */\n}\nfn after() {}\n"
    )
    assert count(text) == (1, 5)


def test_nested_block_comments_and_lifetimes() -> None:
    text = "/* a /* nested } */ still */\nfn f<'a>(x: &'a str) -> &'a str { x }\n"
    assert count(text) == (1, 0)


def test_raw_byte_string_with_brace_inside_test_module() -> None:
    text = (
        "#[cfg(test)]\nmod t {\n"
        '    const B: &[u8] = br#"}" and "{"#;\n'
        '    const R: &str = r##"}"#"##;\n}\n'
        "fn after() {}\n"
    )
    assert count(text) == (1, 5)


def test_const_generic_braces_do_not_end_a_test_module_early() -> None:
    text = (
        "#[cfg(test)]\nmod t {\n"
        "    fn f() -> std::array::IntoIter<u8, { 3 }> {\n"
        "        todo!()\n    }\n}\n"
        "fn prod() {}\n"
    )
    assert count(text) == (1, 6)


def test_cfg_test_comment_or_string_is_not_an_attribute() -> None:
    text = '// #[cfg(test)]\nconst S: &str = "#[cfg(test)]";\nmod m { fn a() {} }\n'
    assert count(text) == (2, 0)


def test_non_module_cfg_test_items_count_as_production() -> None:
    """Documented limitation: only inline modules carry test ownership."""
    text = (
        "struct S {\n    #[cfg(test)]\n    probe: u8,\n    real: u8,\n}\n"
        "#[cfg(test)]\nfn helper() {}\nfn prod() {}\n"
    )
    assert count(text) == (8, 0)


def test_inline_nested_test_module_counted_once() -> None:
    text = (
        "#[cfg(test)]\nmod a {\n    mod b {\n        fn x() {}\n    }\n}\nfn p() {}\n"
    )
    assert count(text) == (1, 6)


def test_declares_modules_flags_external_child_declarations() -> None:
    assert scope.analyze_source("mod child;\nfn a() {}\n").declares_modules
    assert not scope.analyze_source("mod inline { fn a() {} }\n").declares_modules


# -- workspace graph from metadata ----------------------------------------


def _pkg(root: Path, name: str, deps: list[dict], tests: int = 0) -> dict:
    directory = root / "crates" / name
    return {
        "id": f"path+file://{directory}#{name}@0.1.0",
        "name": name,
        "manifest_path": str(directory / "Cargo.toml"),
        "targets": [{"kind": ["lib"]}] + [{"kind": ["test"]}] * tests,
        "dependencies": deps,
    }


def _dep(root: Path, name: str, kind: str | None = None, *, local: bool = True) -> dict:
    return {
        "name": name,
        "kind": kind,
        "path": str(root / "crates" / name) if local else None,
        "source": None if local else "registry+https://example/crates.io-index",
    }


def _metadata(root: Path, packages: list[dict]) -> dict:
    return {
        "workspace_root": str(root),
        "target_directory": str(root / "target"),
        "workspace_members": [p["id"] for p in packages],
        "packages": packages,
    }


def _workspace(tmp_path: Path, spec: dict[str, list[tuple[str, str | None]]]) -> dict:
    packages = []
    for name, deps in spec.items():
        (tmp_path / "crates" / name / "src").mkdir(parents=True)
        (tmp_path / "crates" / name / "src" / "lib.rs").write_text("fn x() {}\n")
        packages.append(
            _pkg(tmp_path, name, [_dep(tmp_path, d, k) for d, k in deps], 1)
        )
    return _metadata(tmp_path, packages)


def _units_for(tmp_path: Path, meta: dict) -> dict[str, scope.UnitSources]:
    crates = scope.load_crates(tmp_path, meta)
    return {
        name: scope.UnitSources(production={(c.directory / "src/lib.rs").resolve()})
        for name, c in crates.items()
    }


def _report(tmp_path: Path, meta: dict) -> dict:
    return scope.static_report(tmp_path, meta, _units_for(tmp_path, meta))


def test_dev_only_dependent_adds_only_itself_to_the_test_set(tmp_path: Path) -> None:
    meta = _workspace(
        tmp_path,
        {"a": [], "b": [("a", "dev")], "c": [("b", None)], "d": [("a", None)]},
    )
    rows = _report(tmp_path, meta)["crates"]
    assert rows["a"]["build_rebuild_set"] == ["d"]
    assert rows["a"]["test_rebuild_set"] == ["b", "d"]  # not c
    assert rows["b"]["build_rebuild_set"] == ["c"]
    assert rows["a"]["direct_dev_dependencies"] == []
    assert rows["b"]["direct_dev_dependencies"] == ["a"]


def test_dev_dependent_of_a_closure_member_is_added(tmp_path: Path) -> None:
    meta = _workspace(
        tmp_path, {"a": [], "b": [("a", None)], "t": [("b", "dev")], "u": [("t", None)]}
    )
    assert _report(tmp_path, meta)["crates"]["a"]["test_rebuild_set"] == ["b", "t"]


def test_conditional_edges_bound_the_build_rebuild_set(tmp_path: Path) -> None:
    meta = _workspace(tmp_path, {"kube": [], "cli": [], "win": []})
    by_name = {p["name"]: p for p in meta["packages"]}
    by_name["cli"]["dependencies"].append({**_dep(tmp_path, "kube"), "optional": True})
    by_name["win"]["dependencies"].append(
        {**_dep(tmp_path, "kube"), "target": "cfg(windows)"}
    )
    row = _report(tmp_path, meta)["crates"]["kube"]
    assert row["build_rebuild_set"] == ["cli", "win"]
    assert row["unconditional_build_rebuild_set"] == []
    assert _report(tmp_path, meta)["crates"]["cli"][
        "direct_conditional_dependencies"
    ] == ["kube"]


def test_an_unconditional_declaration_keeps_the_edge_unconditional(
    tmp_path: Path,
) -> None:
    meta = _workspace(tmp_path, {"core": [], "app": []})
    app = next(p for p in meta["packages"] if p["name"] == "app")
    app["dependencies"] += [
        _dep(tmp_path, "core"),
        {**_dep(tmp_path, "core", "build"), "target": "cfg(unix)"},
    ]
    row = _report(tmp_path, meta)["crates"]["core"]
    assert row["unconditional_build_rebuild_set"] == ["app"]


def test_classification_is_per_crate_and_mixed_when_rows_differ(
    tmp_path: Path,
) -> None:
    meta = _workspace(tmp_path, {"a": [], "b": []})
    units = _units_for(tmp_path, meta)
    report = scope.static_report(tmp_path, meta, units)
    assert report["classification"] == "remaining-as-test"
    units["a"].test_units = 1
    report = scope.static_report(tmp_path, meta, units)
    assert report["crates"]["a"]["classification"] == "test-units"
    assert report["crates"]["b"]["classification"] == "remaining-as-test"
    assert report["classification"] == "mixed"


def test_registry_dependency_with_a_local_name_is_not_an_edge(tmp_path: Path) -> None:
    meta = _workspace(tmp_path, {"serde": [], "app": []})
    app = next(p for p in meta["packages"] if p["name"] == "app")
    app["dependencies"].append(_dep(tmp_path, "serde", local=False))
    assert _report(tmp_path, meta)["crates"]["serde"]["build_rebuild_set"] == []


def test_renamed_inherited_dependency_resolves_by_path(tmp_path: Path) -> None:
    meta = _workspace(tmp_path, {"core": [], "app": []})
    app = next(p for p in meta["packages"] if p["name"] == "app")
    app["dependencies"].append({**_dep(tmp_path, "core"), "rename": "alias"})
    assert _report(tmp_path, meta)["crates"]["core"]["build_rebuild_set"] == ["app"]


def test_test_targets_come_from_cargo_and_report_is_sorted(tmp_path: Path) -> None:
    meta = _workspace(tmp_path, {"z": [], "a": []})
    rows = _report(tmp_path, meta)["crates"]
    assert list(rows) == ["a", "z"]
    assert rows["a"]["test_targets"] == 1


def test_metadata_is_rerooted_onto_the_local_checkout(tmp_path: Path) -> None:
    remote = Path("/remote/ws")
    meta = _metadata(remote, [_pkg(remote, "a", [])])
    (tmp_path / "crates/a/src").mkdir(parents=True)
    assert scope.load_crates(tmp_path, meta)["a"].directory == tmp_path / "crates/a"


def test_static_report_fails_for_a_crate_without_artifacts(tmp_path: Path) -> None:
    meta = _workspace(tmp_path, {"a": [], "b": []})
    units = _units_for(tmp_path, meta)
    del units["b"]
    with pytest.raises(scope.AbortRun, match="no compiler artifacts for: b"):
        scope.static_report(tmp_path, meta, units)


def test_live_metadata_must_describe_the_given_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    (workspace / "crates" / "a").mkdir(parents=True)
    meta = _metadata(workspace, [_pkg(workspace, "a", [])])
    monkeypatch.setattr(scope, "run_cargo_metadata", lambda _root: meta)
    inner = workspace / "crates" / "a"
    with pytest.raises(scope.AbortRun, match=re.escape(f"pass --root {workspace}")):
        scope.load_metadata(inner.resolve())
    assert scope.load_metadata(workspace.resolve()) is meta


# -- artifacts, dep-info and source classification -------------------------


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _emit(
    tmp_path: Path,
    crate: scope.Crate,
    unit_hash: str,
    sources: list[str],
    *,
    test: bool = False,
    kind: str = "lib",
    src_path: str = "src/lib.rs",
) -> str:
    """Write a unit's outputs and dep-info; return its compiler-artifact line."""
    deps = tmp_path / "target" / "debug" / "deps"
    deps.mkdir(parents=True, exist_ok=True)
    stem = crate.name.replace("-", "_")
    rlib = deps / f"lib{stem}-{unit_hash}.rlib"
    rlib.write_text("")
    (deps / f"{stem}-{unit_hash}.d").write_text(f"out: {' '.join(sources)}\n")
    return json.dumps(
        {
            "reason": "compiler-artifact",
            "manifest_path": str(crate.directory / "Cargo.toml"),
            "target": {
                "kind": [kind],
                "name": crate.name,
                "src_path": str(crate.directory / src_path),
            },
            "profile": {"test": test},
            "filenames": [str(rlib)],
        }
    )


def _one_crate(tmp_path: Path) -> scope.Crate:
    meta = _workspace(tmp_path, {"a": []})
    return scope.load_crates(tmp_path, meta)["a"]


def test_production_set_is_the_dep_info_set_including_path_attribute_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    crate = _one_crate(tmp_path)
    for rel in ("src/api.rs", "src/odd_name.rs", "src/gated.rs"):
        _write(crate.directory, rel, "fn a() {}\n")
    # A custom [lib] path (api.rs) and a #[path]-loaded module (odd_name.rs):
    # the compiler lists both, so neither needs any module walking.
    line = _emit(
        tmp_path,
        crate,
        H1,
        ["crates/a/src/api.rs", "crates/a/src/odd_name.rs"],
        src_path="src/api.rs",
    )
    monkeypatch.chdir(tmp_path.parent)  # relative entries resolve against root
    units = scope.collect_unit_sources(line, {"a": crate}, tmp_path)["a"]
    src = crate.directory.resolve() / "src"
    assert units.production == {src / "api.rs", src / "odd_name.rs"}
    assert units.test == set() and units.test_units == 0


def test_test_only_files_are_test_unit_sources_minus_production(tmp_path: Path) -> None:
    crate = _one_crate(tmp_path)
    for rel in ("src/lib.rs", "src/support.rs", "tests/it.rs"):
        _write(crate.directory, rel, "fn a() {}\n")
    prod = _emit(tmp_path, crate, H1, ["crates/a/src/lib.rs"])
    lib_test = _emit(
        tmp_path,
        crate,
        H2,
        ["crates/a/src/lib.rs", "crates/a/src/support.rs"],
        test=True,
    )
    it = _emit(
        tmp_path,
        crate,
        H3,
        ["crates/a/tests/it.rs"],
        test=True,
        kind="test",
        src_path="tests/it.rs",
    )
    units = scope.collect_unit_sources(
        "\n".join([prod, lib_test, it]), {"a": crate}, tmp_path
    )["a"]
    root = crate.directory.resolve()
    assert units.production == {root / "src/lib.rs"}
    assert units.test_units == 2
    assert (
        scope.classify_file(Path("src/lib.rs"), root / "src/lib.rs", units)
        == "production"
    )
    assert (
        scope.classify_file(Path("src/support.rs"), root / "src/support.rs", units)
        == "test"
    )
    assert (
        scope.classify_file(Path("tests/it.rs"), root / "tests/it.rs", units) == "test"
    )


def test_production_dep_info_is_resolved_before_the_test_build(tmp_path: Path) -> None:
    crate = _one_crate(tmp_path)
    prod = _emit(tmp_path, crate, H1, ["crates/a/src/lib.rs"])
    deps = tmp_path / "target" / "debug" / "deps"

    class WarmRunner(scope.Runner):
        def cargo(self, label, args):
            if label == "warm-build":
                return scope.CargoResult(1.0, prod, "", 0)
            # The test build clobbers/removes the production dep-info; it must
            # already have been read.
            (deps / f"a-{H1}.d").unlink()
            test = _emit(tmp_path, crate, H2, ["crates/a/src/lib.rs"], test=True)
            return scope.CargoResult(1.0, test, "", 0)

    runner = WarmRunner(tmp_path, [], True, None)
    warm = runner.warm({"a": crate})
    root = crate.directory.resolve()
    assert warm["units"]["a"].production == {root / "src/lib.rs"}
    assert warm["units"]["a"].test_units == 1


def test_missing_dep_info_is_a_clear_failure(tmp_path: Path) -> None:
    crate = _one_crate(tmp_path)
    line = _emit(tmp_path, crate, H1, ["crates/a/src/lib.rs"])
    (tmp_path / "target/debug/deps" / f"a-{H1}.d").unlink()
    with pytest.raises(scope.AbortRun, match="no dep-info found for unit"):
        scope.collect_unit_sources(line, {"a": crate}, tmp_path)


def _build_script(tmp_path: Path, crate: scope.Crate) -> tuple[str, Path, Path]:
    """A classic-layout build-script unit; its dep-info is not yet written."""
    build_rs = _write(crate.directory, "build.rs", "mod helper;\nfn main() {}\n")
    _write(crate.directory, "build/helper.rs", "fn h() {}\n")
    out = tmp_path / "target/debug/build" / f"a-{H1}"
    out.mkdir(parents=True)
    (tmp_path / "target/debug/deps").mkdir(parents=True, exist_ok=True)
    (out / "build-script-build").write_text("")
    message = json.dumps(
        {
            "reason": "compiler-artifact",
            "manifest_path": str(crate.directory / "Cargo.toml"),
            "target": {
                "kind": ["custom-build"],
                "name": "build-script-build",
                "src_path": str(build_rs),
            },
            "profile": {"test": False},
            "filenames": [str(out / "build-script-build")],
        }
    )
    return message, build_rs, out


def test_build_script_sources_come_from_its_classic_layout_dep_info(
    tmp_path: Path,
) -> None:
    crate = _one_crate(tmp_path)
    message, build_rs, out = _build_script(tmp_path, crate)
    (out / f"build_script_build-{H1}.d").write_text(
        "x: crates/a/build.rs crates/a/build/helper.rs\n"
    )
    units = scope.collect_unit_sources(message, {"a": crate}, tmp_path)["a"]
    helper = (crate.directory / "build/helper.rs").resolve()
    assert units.production == {build_rs.resolve(), helper}
    assert build_rs.resolve() in units.roots and units.lib == set()


def test_build_script_without_dep_info_is_a_clear_failure(tmp_path: Path) -> None:
    crate = _one_crate(tmp_path)
    message, _build_rs, _out = _build_script(tmp_path, crate)
    with pytest.raises(scope.AbortRun, match="no dep-info found for unit"):
        scope.collect_unit_sources(message, {"a": crate}, tmp_path)


def test_a_test_build_contributes_only_its_test_units(tmp_path: Path) -> None:
    crate = _one_crate(tmp_path)
    _write(crate.directory, "src/feature_only.rs", "fn f() {}\n")
    prod = _emit(tmp_path, crate, H1, ["crates/a/src/lib.rs"])
    # The test build's feature-unified library unit lists an extra module.
    unified = _emit(
        tmp_path, crate, H2, ["crates/a/src/lib.rs", "crates/a/src/feature_only.rs"]
    )
    test = _emit(tmp_path, crate, H3, ["crates/a/src/lib.rs"], test=True)
    units = scope.merge_units(
        scope.collect_unit_sources(prod, {"a": crate}, tmp_path),
        scope.collect_unit_sources(
            "\n".join([unified, test]),
            {"a": crate},
            tmp_path,
            classes=frozenset({"test", "example"}),
        ),
    )["a"]
    root = crate.directory.resolve()
    assert units.production == {root / "src/lib.rs"}
    assert units.test_units == 1


def test_hashed_dep_info_wins_over_a_replaced_uplifted_one(tmp_path: Path) -> None:
    debug = tmp_path / "debug"
    (debug / "deps").mkdir(parents=True)
    (debug / "libfoo.rlib").write_text("")
    (debug / "libfoo.d").write_text("x: later unit\n")
    (debug / "deps" / f"foo-{H1}.d").write_text("x: y\n")
    names = [str(debug / "libfoo.rlib"), str(debug / "deps" / f"libfoo-{H1}.rlib")]
    assert scope._unit_dep_info({"filenames": names}) == debug / "deps" / f"foo-{H1}.d"


def test_unit_class_distinguishes_test_example_and_production() -> None:
    def message(kind: str, test: bool = False) -> dict:
        return {"target": {"kind": [kind]}, "profile": {"test": test}}

    assert scope.unit_class(message("lib")) == "production"
    assert scope.unit_class(message("bin")) == "production"
    assert scope.unit_class(message("lib", True)) == "test"
    assert scope.unit_class(message("test")) == "test"
    assert scope.unit_class(message("bench")) == "test"
    assert scope.unit_class(message("example")) == "example"


def test_count_crate_lines_uses_compiler_sets_and_inline_subtraction(
    tmp_path: Path,
) -> None:
    crate = _one_crate(tmp_path)
    root = crate.directory
    _write(
        root, "src/lib.rs", "fn p() {}\n#[cfg(test)]\nmod tests {\n    fn t() {}\n}\n"
    )
    _write(root, "src/support.rs", "fn s() {}\nfn t() {}\n")
    _write(root, "src/gated.rs", "fn g() {}\n")
    _write(root, "tests/it.rs", "fn i() {}\n")
    _write(root, "examples/e.rs", "fn e() {}\n")
    _write(root, "tools/inner/Cargo.toml", "[package]\nname = 'inner'\n")
    _write(root, "tools/inner/src/main.rs", "fn n() {}\n")
    resolved = root.resolve()
    with_tests = scope.UnitSources(
        production={resolved / "src/lib.rs"},
        test={resolved / "src/lib.rs", resolved / "src/support.rs"},
        test_units=1,
    )
    counted = scope.count_crate_lines(crate, with_tests)
    assert counted["production_lines"] == 1 + 1  # p, plus the example
    assert counted["test_lines"] == 4 + 2 + 1  # inline mod, support.rs, tests/it.rs
    assert counted["uncompiled_lines"] == 1  # gated.rs
    # No test units: every file the production build did not compile is test.
    without = scope.UnitSources(production={resolved / "src/lib.rs"})
    counted = scope.count_crate_lines(crate, without)
    assert counted["uncompiled_lines"] == 0
    assert counted["test_lines"] == 4 + 2 + 1 + 1


def test_nested_package_roots_are_not_part_of_the_member(tmp_path: Path) -> None:
    crate = tmp_path / "c"
    _write(crate, "src/lib.rs", "fn p() {}\n")
    _write(crate, "tools/inner/Cargo.toml", "[package]\nname = 'inner'\n")
    _write(crate, "tools/inner/src/main.rs", "fn a() {}\nfn b() {}\n")
    _write(crate, "tests/t.rs", "fn t() {}\n")
    assert [p.name for p in scope._rs_files(crate)] == ["lib.rs", "t.rs"]


# -- dep-info discovery -----------------------------------------------------


def test_dep_info_is_found_for_uplifted_lib_and_bin_and_split_build_dir(
    tmp_path: Path,
) -> None:
    debug = tmp_path / "debug"
    out = debug / "build" / "a" / H1 / "out"
    out.mkdir(parents=True)
    (debug / "liba.rlib").write_text("")
    (debug / "liba.d").write_text("x: y\n")
    assert scope._unit_dep_info({"filenames": [str(debug / "liba.rlib")]}) == (
        debug / "liba.d"
    )
    (out / f"libb-{H2}.rmeta").write_text("")
    (out / f"b-{H2}.d").write_text("x: y\n")
    unit = {"filenames": [str(debug / "libb.rlib"), str(out / f"libb-{H2}.rmeta")]}
    assert scope._unit_dep_info(unit) == out / f"b-{H2}.d"
    (debug / "my-bin").write_text("")
    (debug / "my-bin.d").write_text("x: y\n")
    exe = {"filenames": [], "executable": str(debug / "my-bin")}
    assert scope._unit_dep_info(exe) == debug / "my-bin.d"
    assert scope._unit_dep_info({"filenames": [str(debug / "none.rlib")]}) is None


def test_dep_info_search_matches_the_exact_unit_hash_in_both_layouts(
    tmp_path: Path,
) -> None:
    classic = tmp_path / "classic" / "debug"
    (classic / "deps").mkdir(parents=True)
    (classic / "libfoo.rlib").write_text("")
    (classic / "deps" / f"foo-{H1}.d").write_text("x: y\n")
    (classic / "deps" / f"foo-{H2}.d").write_text("x: other unit\n")
    names = [str(classic / "libfoo.rlib"), str(classic / "deps" / f"libfoo-{H1}.rlib")]
    assert (
        scope._unit_dep_info({"filenames": names}) == classic / "deps" / f"foo-{H1}.d"
    )
    split = tmp_path / "split" / "debug"
    out = split / "build" / "foo" / H1 / "out"
    out.mkdir(parents=True)
    (split / "libfoo.rlib").write_text("")
    (out / "dep-info.d").write_text("x: y\n")
    unit = {"filenames": [str(split / "libfoo.rlib"), str(out / "libfoo.rmeta")]}
    assert scope._unit_dep_info(unit) == out / "dep-info.d"


def test_dep_info_never_guesses_by_newest_mtime(tmp_path: Path) -> None:
    debug = tmp_path / "debug"
    (debug / "deps").mkdir(parents=True)
    (debug / "libfoo.rlib").write_text("")  # uplifted: names no unit hash
    (debug / "deps" / f"foo-{H1}.d").write_text("x: y\n")
    (debug / "deps" / f"foo-{H2}.d").write_text("x: y\n")
    assert scope._unit_dep_info({"filenames": [str(debug / "libfoo.rlib")]}) is None


# -- leaf selection and overrides -----------------------------------------


def test_leaf_pick_uses_production_sources_only(tmp_path: Path) -> None:
    crate = _one_crate(tmp_path)
    src = crate.directory / "src"
    body = "fn a() {}\n" * 6
    (src / "lib.rs").write_text("mod leaf;\n")
    (src / "leaf.rs").write_text(body)
    (src / "other.rs").write_text(body + body)
    (src / "decl.rs").write_text("mod x;\n" + body)
    (src / "tiny.rs").write_text("fn a() {}\n")
    outside = _write(crate.directory, "tests/helper.rs", body)
    production = {
        p.resolve()
        for p in (src / "lib.rs", src / "leaf.rs", src / "other.rs", src / "decl.rs")
    } | {(src / "tiny.rs").resolve(), outside.resolve()}
    units = scope.UnitSources(production=production)
    assert scope.pick_leaf_file(crate, units) == (src / "leaf.rs").resolve()
    only_decl = scope.UnitSources(production={(src / "decl.rs").resolve()})
    assert scope.pick_leaf_file(crate, only_decl) is None


def test_leaf_pick_skips_unit_roots_and_prefers_library_sources(
    tmp_path: Path,
) -> None:
    crate = _one_crate(tmp_path)
    src = crate.directory / "src"
    small, larger = "fn a() {}\n" * 6, "fn a() {}\n" * 9
    tool = _write(crate.directory, "src/bin/tool.rs", small).resolve()
    bin_child = _write(crate.directory, "src/bin_only.rs", small).resolve()
    lib_leaf = _write(crate.directory, "src/lib_leaf.rs", larger).resolve()
    lib = (src / "lib.rs").resolve()
    units = scope.UnitSources(
        production={tool, bin_child, lib_leaf, lib},
        roots={tool, lib},
        lib={lib, lib_leaf},
    )
    assert scope.pick_leaf_file(crate, units) == lib_leaf
    # Without a library only non-root binary sources remain eligible.
    bin_only = scope.UnitSources(production={tool, bin_child}, roots={tool})
    assert scope.pick_leaf_file(crate, bin_only) == bin_child


def test_an_included_expression_file_is_never_a_probe_leaf(tmp_path: Path) -> None:
    crate = _one_crate(tmp_path)
    table = _write(crate.directory, "src/table.rs", "[\n1,\n2,\n3,\n4,\n5,\n]\n")
    units = scope.UnitSources(production={table.resolve()})
    assert scope.pick_leaf_file(crate, units) is None
    runner = SimpleNamespace(root=tmp_path)
    with pytest.raises(scope.AbortRun, match="does not open with an item"):
        scope._choose_leaf(runner, {}, "a", {"a": "crates/a/src/table.rs"}, units)


def test_override_must_be_a_production_source(tmp_path: Path) -> None:
    runner = SimpleNamespace(root=tmp_path)
    support = _write(tmp_path, "crates/a/src/support.rs", "fn s() {}\n")
    units = scope.UnitSources(production=set(), test={support.resolve()}, test_units=1)
    with pytest.raises(scope.AbortRun, match="not a production source"):
        scope._choose_leaf(runner, {}, "a", {"a": "crates/a/src/support.rs"}, units)
    units.production.add(support.resolve())
    leaf = scope._choose_leaf(runner, {}, "a", {"a": "crates/a/src/support.rs"}, units)
    assert leaf == support.resolve()


def test_override_parsing_rejects_malformed_and_unselected_keys() -> None:
    assert scope.parse_overrides(["a=src/x.rs"], ["a", "b"]) == {"a": "src/x.rs"}
    for bad in ("a", "=x.rs", "a="):
        with pytest.raises(scope.AbortRun, match="CRATE=RELPATH"):
            scope.parse_overrides([bad], ["a"])
    with pytest.raises(scope.AbortRun, match="not selected: c"):
        scope.parse_overrides(["c=src/x.rs"], ["a", "b"])


# -- dynamic safety --------------------------------------------------------


class StubRunner(scope.Runner):
    def __init__(self, root: Path, codes: list[int], *, tests: bool = False) -> None:
        super().__init__(root, [], tests, None)
        self.codes = codes
        self.calls: list[str] = []

    def cargo(self, label: str, args: list[str]) -> scope.CargoResult:
        self.calls.append(label)
        code = self.codes.pop(0) if self.codes else 0
        return scope.CargoResult(1.0, "", "   Compiling a v0.1.0\n", code)


def _leaf(tmp_path: Path) -> tuple[Path, bytes, int]:
    leaf = tmp_path / "leaf.rs"
    leaf.write_bytes(b"fn a() {}\n")
    old = 1_600_000_000_000_000_000
    os.utime(leaf, ns=(old, old))
    return leaf, b"fn a() {}\n", old


def test_measure_edit_restores_bytes_and_never_backdates(tmp_path: Path) -> None:
    leaf, original, old = _leaf(tmp_path)
    runner = StubRunner(tmp_path, [0, 0])
    measured = scope.measure_edit(runner, "a", leaf, ["a"])
    assert measured["recompiled"] == ["a"]
    assert leaf.read_bytes() == original
    # A current mtime makes any other build that saw the marked bytes rebuild.
    assert leaf.stat().st_mtime_ns > old
    assert runner.calls == ["edit-a-0", "reconverge-a-0"]


def test_edit_build_failure_restores_file_without_backdating_and_aborts(
    tmp_path: Path,
) -> None:
    leaf, original, old = _leaf(tmp_path)
    runner = StubRunner(tmp_path, [101])
    with pytest.raises(scope.AbortRun):
        scope.measure_edit(runner, "a", leaf, ["a"])
    assert leaf.read_bytes() == original
    assert leaf.stat().st_mtime_ns != old
    assert runner.calls == ["edit-a-0"]  # no reconvergence attempted


def test_reconvergence_failure_restores_file_without_backdating_and_aborts(
    tmp_path: Path,
) -> None:
    leaf, original, old = _leaf(tmp_path)
    with pytest.raises(scope.AbortRun):
        scope.measure_edit(StubRunner(tmp_path, [0, 101]), "a", leaf, ["a"])
    assert leaf.read_bytes() == original
    assert leaf.stat().st_mtime_ns != old


@posix_only
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_termination_signal_restores_the_leaf_without_backdating(
    tmp_path: Path, signum: int
) -> None:
    leaf, original, old = _leaf(tmp_path)

    class KilledRunner(StubRunner):
        def cargo(self, label, args):
            os.kill(os.getpid(), signum)  # delivered while "waiting for cargo"
            return super().cargo(label, args)

    with scope.terminate_as_abort(), pytest.raises(scope.Interrupted):
        scope.measure_edit(KilledRunner(tmp_path, []), "a", leaf, ["a"])
    assert leaf.read_bytes() == original
    assert leaf.stat().st_mtime_ns != old


@posix_only
def test_a_signal_during_the_restore_is_held_until_the_leaf_is_whole(
    tmp_path: Path,
) -> None:
    leaf, original, old = _leaf(tmp_path)
    real_write = Path.write_bytes

    def write_then_signal(self: Path, data: bytes) -> int:
        written = real_write(self, data)
        if data == original:  # the restoring write
            os.kill(os.getpid(), signal.SIGTERM)
        return written

    class KilledRunner(StubRunner):
        def cargo(self, label, args):
            os.kill(os.getpid(), signal.SIGINT)
            return super().cargo(label, args)

    with (
        scope.terminate_as_abort(),
        pytest.MonkeyPatch.context() as patch,
        pytest.raises(scope.Interrupted),
    ):
        patch.setattr(Path, "write_bytes", write_then_signal)
        scope.measure_edit(KilledRunner(tmp_path, []), "a", leaf, ["a"])
    assert leaf.read_bytes() == original
    assert leaf.stat().st_mtime_ns != old


@posix_only
def test_a_recorded_signal_terminates_a_running_cargo_and_aborts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "cargo"
    fake.write_text("#!/bin/sh\nexec sleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    runner = scope.Runner(tmp_path, [], False, None)
    with scope.terminate_as_abort():
        threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGTERM)).start()
        started = time.monotonic()
        with pytest.raises(scope.Interrupted):
            runner.cargo("build", ["build"])
    assert time.monotonic() - started < 10


@posix_only
def test_a_cargo_ignoring_sigterm_is_killed_after_the_grace_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "cargo"
    fake.write_text("#!/bin/sh\ntrap '' TERM\nexec sleep 60\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(scope, "TERMINATE_GRACE", 0.5)
    runner = scope.Runner(tmp_path, [], False, None)
    with scope.terminate_as_abort():
        threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGTERM)).start()
        started = time.monotonic()
        with pytest.raises(scope.Interrupted):
            runner.cargo("build", ["build"])
    assert time.monotonic() - started < 20


def _gone(pid: int) -> bool:
    """No such process, or only a zombie awaiting its (container) reaper."""
    stat = Path(f"/proc/{pid}/stat")
    if stat.parent.parent.is_dir() and Path("/proc/self").exists():
        try:
            return stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
        except FileNotFoundError:
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


@posix_only
def test_escalation_kills_the_whole_cargo_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    child_pid = tmp_path / "child.pid"
    fake = bin_dir / "cargo"
    # cargo spawns a "rustc" that ignores SIGTERM, then exits on SIGTERM itself.
    fake.write_text(
        "#!/bin/sh\n"
        f"sh -c 'trap \"\" TERM; echo $$ > {child_pid}; exec sleep 120' &\n"
        "wait\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(scope, "TERMINATE_GRACE", 0.5)
    runner = scope.Runner(tmp_path, [], False, None)

    def interrupt_once_spawned() -> None:
        deadline = time.monotonic() + 10
        while not child_pid.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.1)
        os.kill(os.getpid(), signal.SIGTERM)

    with scope.terminate_as_abort():
        threading.Thread(target=interrupt_once_spawned, daemon=True).start()
        started = time.monotonic()
        with pytest.raises(scope.Interrupted):
            runner.cargo("build", ["build"])
    # Killing only cargo would leave the child holding cargo's output pipes, so
    # the tool would block until the child exited on its own (120 s).
    assert time.monotonic() - started < 15
    pid = int(child_pid.read_text())
    deadline = time.monotonic() + 5
    while not _gone(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _gone(pid), "the SIGTERM-ignoring child outlived the escalation"


@posix_only
def test_escalation_does_not_wait_on_a_pipe_held_outside_the_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    escapee_pid = tmp_path / "escapee.pid"
    fake = bin_dir / "cargo"
    # A grandchild leaves cargo's process group (new session) but keeps the
    # inherited stdout/stderr pipes open, so the group SIGKILL cannot reach it.
    fake.write_text(
        "#!/bin/sh\n"
        f"python3 -c 'import os, time; os.setsid(); "
        f'open("{escapee_pid}", "w").write(str(os.getpid())); time.sleep(120)\' &\n'
        "trap '' TERM\n"
        "exec sleep 120\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(scope, "TERMINATE_GRACE", 0.5)
    runner = scope.Runner(tmp_path, [], False, None)

    def interrupt_once_spawned() -> None:
        deadline = time.monotonic() + 10
        while not escapee_pid.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.1)
        os.kill(os.getpid(), signal.SIGTERM)

    try:
        with scope.terminate_as_abort():
            threading.Thread(target=interrupt_once_spawned, daemon=True).start()
            started = time.monotonic()
            with pytest.raises(scope.Interrupted):
                runner.cargo("build", ["build"])
        # Grace for SIGTERM plus the bounded drain, not the escapee's 120 s.
        assert time.monotonic() - started < 15
    finally:
        if escapee_pid.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(escapee_pid.read_text()), signal.SIGKILL)


@posix_only
def test_a_signal_as_cargo_succeeds_still_aborts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "cargo"
    fake.write_text("#!/bin/sh\nkill -TERM $PPID\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    runner = scope.Runner(tmp_path, [], False, None)
    with scope.terminate_as_abort(), pytest.raises(scope.Interrupted):
        runner.cargo("build", ["build"])


@posix_only
def test_a_signal_during_reconvergence_never_backdates(tmp_path: Path) -> None:
    leaf, original, old = _leaf(tmp_path)

    class LateSignal(StubRunner):
        def cargo(self, label, args):
            if label.startswith("reconverge"):
                os.kill(os.getpid(), signal.SIGTERM)  # cargo still exits 0
            return super().cargo(label, args)

    with scope.terminate_as_abort(), pytest.raises(scope.Interrupted):
        scope.measure_edit(LateSignal(tmp_path, []), "a", leaf, ["a"])
    assert leaf.read_bytes() == original
    assert leaf.stat().st_mtime_ns != old


@posix_only
def test_a_signal_after_the_last_checkpoint_aborts_on_exit() -> None:
    with pytest.raises(scope.Interrupted), scope.terminate_as_abort():
        os.kill(os.getpid(), signal.SIGTERM)


def test_touch_after_moves_the_mtime_past_the_instant(tmp_path: Path) -> None:
    leaf, _original, old = _leaf(tmp_path)
    scope.touch_after(leaf, old)
    assert leaf.stat().st_mtime_ns > old
    later = leaf.stat().st_mtime_ns
    scope.touch_after(leaf, later)
    assert leaf.stat().st_mtime_ns > later


def test_signal_handlers_are_restored_after_the_run() -> None:
    before = signal.getsignal(signal.SIGTERM)
    with scope.terminate_as_abort():
        assert signal.getsignal(signal.SIGTERM) is not before
    assert signal.getsignal(signal.SIGTERM) is before


def test_the_lock_is_the_checkouts_manifest_whatever_the_temp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "elsewhere"))
    assert scope.lock_path(root) == root.resolve() / "Cargo.toml"
    assert scope.lock_path(root / "." / "") == scope.lock_path(root)


@posix_only
def test_second_run_cannot_take_the_exclusive_lock(tmp_path: Path) -> None:
    lock = tmp_path / "Cargo.toml"
    lock.write_text("[workspace]\n")
    with (
        scope.exclusive_lock(lock),
        pytest.raises(scope.AbortRun, match="another run holds the lock"),
        scope.exclusive_lock(lock),
    ):
        pass
    with scope.exclusive_lock(lock):  # free again once released
        pass
    assert lock.read_text() == "[workspace]\n"  # locking never writes it


@posix_only
def test_static_builds_wait_for_no_probe_and_share_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meta = _workspace(tmp_path, {"a": []})
    (tmp_path / "Cargo.toml").write_text("[workspace]\n")
    calls: list[list[str]] = []
    monkeypatch.setattr(scope, "cargo_json_in", lambda *a: calls.append(a[3]) or "")
    args = scope.build_parser().parse_args(["--target-dir", str(tmp_path / "t")])
    with (
        scope.exclusive_lock(scope.lock_path(tmp_path)),  # a dynamic probe
        pytest.raises(scope.AbortRun, match="another run holds the lock"),
    ):
        scope.static_units(args, tmp_path, meta)
    assert calls == []
    with scope.exclusive_lock(scope.lock_path(tmp_path), shared=True):
        scope.static_units(args, tmp_path, meta)  # static runs coexist
    assert len(calls) == 2


def test_a_binary_only_leaf_is_not_compared_with_the_library_closure(
    tmp_path: Path,
) -> None:
    crate = scope.Crate("a", "crates/a", tmp_path, 0)
    lib_leaf = _write(tmp_path, "src/lib_leaf.rs", "fn a() {}\n" * 6).resolve()
    cli = _write(tmp_path, "src/cli.rs", "fn c() {}\n" * 6).resolve()
    units = scope.UnitSources(production={lib_leaf, cli}, lib={lib_leaf})
    report = {
        "crates": {
            "a": {
                "test_rebuild_set": ["b"],
                "build_rebuild_set": ["b"],
                "unconditional_build_rebuild_set": ["b"],
            }
        }
    }
    row = scope._measure_crate(
        StubRunner(tmp_path, []), {"a": crate}, "a", {"a": "src/cli.rs"}, report, units
    )
    assert row["leaf_in_library"] is False
    assert row["matches_static_closure"] is None
    row = scope._measure_crate(
        StubRunner(tmp_path, []), {"a": crate}, "a", {}, report, units
    )
    assert row["leaf_in_library"] is True
    assert row["matches_static_closure"] is False  # b did not recompile


def test_probe_warms_its_exact_commands_before_editing(tmp_path: Path) -> None:
    crate = scope.Crate("a", "crates/a", tmp_path, 0)
    leaf = _write(tmp_path, "src/leaf.rs", "fn a() {}\n" * 6)
    units = scope.UnitSources(production={leaf.resolve()})
    report = {
        "crates": {
            "a": {
                "test_rebuild_set": ["b"],
                "build_rebuild_set": [],
                "unconditional_build_rebuild_set": [],
            }
        }
    }
    runner = StubRunner(tmp_path, [], tests=True)
    row = scope._measure_crate(runner, {"a": crate}, "a", {}, report, units)
    assert runner.calls == [
        "warm-a-0",
        "warm-a-1",
        "edit-a-0",
        "edit-a-1",
        "reconverge-a-0",
        "reconverge-a-1",
    ]
    assert row["leaf_file"] == "src/leaf.rs"
    steps = runner.steps(["a", "b"])
    assert steps[1][-4:] == ["-p", "a", "-p", "b"]


# -- git cleanliness -------------------------------------------------------


def test_git_state_absent_without_dot_git(tmp_path: Path) -> None:
    assert scope.git_state(tmp_path) == "absent"


def test_git_state_refuses_when_status_fails(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    (tmp_path / ".git").mkdir()  # not a repository: `git status` fails
    with pytest.raises(scope.AbortRun, match="cannot establish cleanliness"):
        scope.git_state(tmp_path)


def test_git_state_refuses_when_git_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(scope.shutil, "which", lambda _name: None)
    with pytest.raises(scope.AbortRun, match="cannot establish cleanliness"):
        scope.git_state(tmp_path)


def test_an_unverifiable_ancestor_worktree_is_not_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".git").mkdir()  # not a repository git can open
    nested = tmp_path / "rust"
    nested.mkdir()
    if shutil.which("git") is not None:
        with pytest.raises(scope.AbortRun, match="cannot establish cleanliness"):
            scope.git_state(nested)
    monkeypatch.setattr(scope.shutil, "which", lambda _name: None)
    with pytest.raises(scope.AbortRun, match="git is missing"):
        scope.git_state(nested)


def test_git_state_checks_a_workspace_nested_below_the_git_root(
    tmp_path: Path,
) -> None:
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    nested = tmp_path / "rust"
    nested.mkdir()
    assert scope.git_state(nested) == "clean"
    (nested / "lib.rs").write_text("fn a() {}\n")
    with pytest.raises(scope.AbortRun, match="dirty"):
        scope.git_state(nested)


def test_git_state_sees_untracked_files_even_when_git_hides_them(
    tmp_path: Path,
) -> None:
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    run = lambda *a: subprocess.run(  # noqa: E731
        ["git", *a], cwd=tmp_path, check=True, capture_output=True
    )
    run("init", "-q")
    run("config", "status.showUntrackedFiles", "no")
    (tmp_path / "new.rs").write_text("fn a() {}\n")
    with pytest.raises(scope.AbortRun, match="dirty"):
        scope.git_state(tmp_path)


# -- entry point -----------------------------------------------------------


def test_static_mode_without_a_target_dir_fails_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meta = _workspace(tmp_path, {"a": []})
    monkeypatch.setattr(scope, "run_cargo_metadata", lambda _root: meta)
    assert scope.main(["--root", str(tmp_path)]) == 1


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--mode", "dynamic", "--target-dir", "t"], "--target-dir not used"),
        (["--crates", "a"], "--crates not used in static"),
        (["--tests"], "--tests not used in static"),
    ],
)
def test_options_the_mode_would_ignore_are_rejected(
    argv: list[str], message: str
) -> None:
    args = scope.build_parser().parse_args(argv)
    with pytest.raises(scope.AbortRun, match=message):
        scope.validate_mode_options(args)


def test_revision_comes_from_git_with_the_tree_state(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    run = lambda *a: subprocess.run(  # noqa: E731
        ["git", *a], cwd=tmp_path, check=True, capture_output=True, text=True
    )
    run("init", "-q")
    run("config", "user.name", "t")
    run("config", "user.email", "t@e.invalid")
    run("commit", "-q", "--allow-empty", "-m", "one")
    head = run("rev-parse", "HEAD").stdout.strip()
    assert scope.source_revision(tmp_path, "ignored") == {
        "source": "git",
        "head": head,
        "tree": "clean",
    }
    (tmp_path / "new.rs").write_text("fn a() {}\n")
    assert scope.source_revision(tmp_path, None)["tree"] == "dirty"


def test_revision_without_git_is_the_label_or_loudly_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scope.shutil, "which", lambda _name: None)
    labelled = scope.source_revision(tmp_path, "abc123")
    assert labelled == {"source": "label", "head": "abc123", "tree": "unknown"}
    unknown = scope.source_revision(tmp_path, None)
    assert unknown["head"] == "unknown"
    report = {"revision": unknown, "classification": "test-units", "crates": {}}
    assert scope.render_markdown(report).startswith("Revision: UNKNOWN")
    report["revision"] = labelled
    assert scope.render_markdown(report).startswith("Revision: abc123")


def test_an_unreadable_head_inside_a_worktree_is_unverified(
    tmp_path: Path,
) -> None:
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)  # no HEAD yet
    revision = scope.source_revision(tmp_path, "label-is-not-used")
    assert revision["source"] == "unverified"
    report = {"revision": revision, "classification": "test-units", "crates": {}}
    assert scope.render_markdown(report).startswith("Revision: UNVERIFIED")


def test_main_returns_one_on_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scope.shutil, "which", lambda _name: None)
    assert scope.main(["--root", str(tmp_path)]) == 1
