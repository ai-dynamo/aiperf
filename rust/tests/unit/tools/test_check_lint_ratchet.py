# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The lint count ratchet must fail on a rise and on an unrecorded drop, for every lint set."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools import check_lint_ratchet as ratchet


def diag(
    crate: str, lint: str, file: str, line: int, col: int = 5, level: str = "warning"
) -> str:
    return json.dumps(
        {
            "reason": "compiler-message",
            "package_id": f"path+file:///repo/crates/{crate}#aiperf-{crate}@0.16.0-dev.0",
            "message": {
                "level": level,
                "message": "used",
                "code": {"code": f"clippy::{lint}"},
                "spans": [
                    {
                        "is_primary": True,
                        "file_name": file,
                        "line_start": line,
                        "column_start": col,
                    }
                ],
            },
        }
    )


FINISHED = json.dumps({"reason": "build-finished", "success": True})
FAILED = json.dumps({"reason": "build-finished", "success": False})


def run(
    tmp_path: Path,
    lines: list[str],
    baseline: dict | None,
    *extra: str,
    finished: str | None = FINISHED,
    lint_set: str = "panic",
) -> int:
    stream = tmp_path / "in.json"
    body = [*lines, finished] if finished is not None else lines
    stream.write_text("\n".join(body) + "\n", encoding="utf-8")
    base = tmp_path / "baseline.json"
    if baseline is not None:
        base.write_text(json.dumps(baseline), encoding="utf-8")
    return ratchet.main(
        [str(stream), "--set", lint_set, "--baseline", str(base), *extra]
    )


def test_package_name_handles_both_cargo_spellings() -> None:
    assert (
        ratchet.package_name("path+file:///r/crates/core#aiperf-core@0.16.0-dev.0")
        == "aiperf-core"
    )
    assert ratchet.package_name("path+file:///r/crates/core#0.16.0-dev.0") == "core"
    assert (
        ratchet.package_name("aiperf-core 0.16.0-dev.0 (path+file:///r/crates/core)")
        == "aiperf-core"
    )


def test_matching_counts_pass(tmp_path: Path) -> None:
    lines = [
        diag("core", "unwrap_used", "a.rs", 1),
        diag("core", "unwrap_used", "a.rs", 2),
    ]
    assert run(tmp_path, lines, {"aiperf-core": {"unwrap_used": 2}}) == 0


def test_duplicate_diagnostics_count_once(tmp_path: Path) -> None:
    lines = [diag("core", "panic", "a.rs", 1)] * 3
    assert run(tmp_path, lines, {"aiperf-core": {"panic": 1}}) == 0


def test_rise_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lines = [
        diag("core", "expect_used", "a.rs", 1),
        diag("core", "expect_used", "a.rs", 2),
    ]
    assert run(tmp_path, lines, {"aiperf-core": {"expect_used": 1}}) == 1
    err = capsys.readouterr().err
    assert "aiperf-core clippy::expect_used: 1 -> 2" in err
    assert "new panic-lint sites (counts must not rise)" in err


def test_rise_lists_the_reported_sites_sorted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = [
        diag("core", "panic", "z.rs", 9),
        diag("core", "panic", "a.rs", 12),
        diag("core", "panic", "a.rs", 3),
        diag("core", "expect_used", "q.rs", 1),
    ]
    baseline = {"aiperf-core": {"panic": 2, "expect_used": 1}}
    assert run(tmp_path, lines, baseline) == 1
    err = capsys.readouterr().err
    sites = [
        line.strip()
        for line in err.splitlines()
        if " clippy::panic a.rs" in line or " clippy::panic z.rs" in line
    ]
    assert sites == [
        "aiperf-core clippy::panic a.rs:3:5",
        "aiperf-core clippy::panic a.rs:12:5",
        "aiperf-core clippy::panic z.rs:9:5",
    ]
    # A pair that did not rise is not listed.
    assert "q.rs" not in err


def test_new_lint_in_new_crate_fails(tmp_path: Path) -> None:
    assert (
        run(
            tmp_path,
            [diag("kube", "todo", "a.rs", 1)],
            {"aiperf-core": {"panic": 1}, "aiperf-kube": {}},
        )
        == 1
    )


def test_drop_without_baseline_edit_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        run(tmp_path, [diag("core", "panic", "a.rs", 1)], {"aiperf-core": {"panic": 2}})
        == 1
    )
    err = capsys.readouterr().err
    assert "update the baseline (lower it)" in err
    assert "aiperf-core clippy::panic: 2 -> 1" in err


def test_write_baseline_round_trips(tmp_path: Path) -> None:
    lines = [
        diag("core", "unreachable", "a.rs", 1),
        diag("kube", "expect_used", "b.rs", 4),
    ]
    assert run(tmp_path, lines, None, "--write-baseline") == 0
    written = json.loads((tmp_path / "baseline.json").read_text(encoding="utf-8"))
    assert written == {
        "aiperf-core": {"unreachable": 1},
        "aiperf-kube": {"expect_used": 1},
    }
    assert run(tmp_path, lines, written) == 0


def test_compiler_error_is_not_a_pass(tmp_path: Path) -> None:
    assert run(tmp_path, [diag("core", "panic", "a.rs", 1, level="error")], {}) == 2


def test_stream_without_a_successful_build_is_not_an_observation(
    tmp_path: Path,
) -> None:
    lines = [diag("core", "panic", "a.rs", 1)]
    baseline = {"aiperf-core": {"panic": 1}}
    # Not JSON / cargo never finished: error, even when the counts would match.
    assert run(tmp_path, ["not json"], baseline, finished=None) == 2
    assert run(tmp_path, lines, baseline, finished=None) == 2
    # Cargo reported failure.
    assert run(tmp_path, lines, baseline, finished=FAILED) == 2


def test_zero_sites_after_a_successful_build_passes_an_empty_baseline(
    tmp_path: Path,
) -> None:
    assert run(tmp_path, [], {}) == 0


def test_zero_sites_after_a_successful_build_still_requires_lowering_the_baseline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(tmp_path, [], {"aiperf-core": {"panic": 1}}) == 1
    assert "update the baseline (lower it)" in capsys.readouterr().err


def test_write_baseline_accepts_a_successful_zero_site_build(tmp_path: Path) -> None:
    assert run(tmp_path, [], {"aiperf-core": {"panic": 1}}, "--write-baseline") == 0
    assert json.loads((tmp_path / "baseline.json").read_text(encoding="utf-8")) == {}


def test_other_lints_are_ignored(tmp_path: Path) -> None:
    lines = [
        diag("core", "needless_return", "a.rs", 1),
        diag("core", "panic", "a.rs", 2),
    ]
    assert run(tmp_path, lines, {"aiperf-core": {"panic": 1}}) == 0


def test_failed_run_never_blanks_the_baseline(tmp_path: Path) -> None:
    base = tmp_path / "baseline.json"
    base.write_text(json.dumps({"aiperf-core": {"panic": 1}}), encoding="utf-8")
    assert run(tmp_path, ["not json"], None, "--write-baseline", finished=None) == 2
    assert run(tmp_path, [], None, "--write-baseline", finished=FAILED) == 2
    assert json.loads(base.read_text(encoding="utf-8")) == {"aiperf-core": {"panic": 1}}


def test_permanently_allowed_crates_are_not_counted(tmp_path: Path) -> None:
    lines = [
        diag("core", "panic", "a.rs", 1),
        diag("macros", "expect_used", "m.rs", 1),
        diag("test-support", "unwrap_used", "t.rs", 1),
    ]
    assert run(tmp_path, lines, {"aiperf-core": {"panic": 1}}) == 0


def test_cast_set_counts_cast_lints_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = [
        diag("results", "cast_precision_loss", "m.rs", 1),
        diag("results", "cast_sign_loss", "m.rs", 2),
        diag("results", "unwrap_used", "m.rs", 3),
    ]
    baseline = {"aiperf-results": {"cast_precision_loss": 1, "cast_sign_loss": 1}}
    assert run(tmp_path, lines, baseline, lint_set="cast") == 0
    # The panic set ignores the cast diagnostics in the same stream.
    assert run(tmp_path, lines, {"aiperf-results": {"unwrap_used": 1}}) == 0
    capsys.readouterr()
    lines.append(diag("results", "cast_possible_truncation", "m.rs", 4))
    assert run(tmp_path, lines, baseline, lint_set="cast") == 1
    err = capsys.readouterr().err
    assert "cast-lint ratchet: new cast-lint sites (counts must not rise)" in err
    assert "aiperf-results clippy::cast_possible_truncation m.rs:4:5" in err
    assert "try_from" in err


def test_cast_set_write_baseline_orders_by_set_lints(tmp_path: Path) -> None:
    lines = [
        diag("core", "cast_precision_loss", "a.rs", 1),
        diag("core", "cast_possible_truncation", "a.rs", 2),
    ]
    assert run(tmp_path, lines, None, "--write-baseline", lint_set="cast") == 0
    text = (tmp_path / "baseline.json").read_text(encoding="utf-8")
    assert json.loads(text) == {
        "aiperf-core": {"cast_possible_truncation": 1, "cast_precision_loss": 1}
    }
    assert text.index("cast_possible_truncation") < text.index("cast_precision_loss")


def test_every_set_has_a_committed_baseline_and_disjoint_lints() -> None:
    seen: set[str] = set()
    for name, lint_set in ratchet.LINT_SETS.items():
        assert lint_set.baseline.is_file(), name
        assert isinstance(
            json.loads(lint_set.baseline.read_text(encoding="utf-8")), dict
        )
        assert not seen & set(lint_set.lints), name
        seen |= set(lint_set.lints)


def test_print_force_warn_lists_the_named_sets(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert ratchet.main(["--print-force-warn", "panic", "cast", "parser"]) == 0
    words = capsys.readouterr().out.split()
    expected = [
        lint
        for name in ("panic", "cast", "parser")
        for lint in ratchet.LINT_SETS[name].lints
    ]
    assert words[0::2] == ["--force-warn"] * len(expected)
    assert words[1::2] == [f"clippy::{lint}" for lint in expected]


def test_set_is_required_for_a_comparison(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        ratchet.main([str(tmp_path / "in.json")])
    assert exit_info.value.code == 2


def test_parser_set_counts_only_scoped_files(tmp_path: Path) -> None:
    lines = [
        diag(
            "core",
            "indexing_slicing",
            "crates/core/src/transport_http_wire/sse/reader.rs",
            1,
        ),
        diag(
            "core",
            "arithmetic_side_effects",
            "crates/core/src/transport_http_wire/sse.rs",
            2,
        ),
        # Same lint outside the scope: not counted.
        diag("core", "indexing_slicing", "crates/core/src/rng.rs", 3),
        # A sibling whose name only shares a prefix with a scoped file: not counted.
        diag(
            "mock-server", "indexing_slicing", "crates/mock-server/src/grpc.rs.bak", 4
        ),
        diag(
            "mock-server", "indexing_slicing", "crates/mock-server/src/grpc/riva.rs", 5
        ),
    ]
    baseline = {
        "aiperf-core": {"arithmetic_side_effects": 1, "indexing_slicing": 1},
        "aiperf-mock-server": {"indexing_slicing": 1},
    }
    assert run(tmp_path, lines, baseline, lint_set="parser") == 0


def test_parser_scope_matches_windows_separators() -> None:
    assert ratchet.in_scope(
        "crates\\mock-server\\src\\http_core.rs", ratchet.PARSER_SCOPE
    )
    assert not ratchet.in_scope(
        "crates/mock-server/src/handlers.rs", ratchet.PARSER_SCOPE
    )
    assert ratchet.in_scope("anything.rs", ())


def test_parser_scope_paths_exist() -> None:
    root = Path(__file__).resolve().parents[3]
    for path in ratchet.PARSER_SCOPE:
        target = root / path.rstrip("/")
        if path.endswith("/"):
            assert target.is_dir(), path
        else:
            assert target.is_file() and path.endswith(".rs"), path
