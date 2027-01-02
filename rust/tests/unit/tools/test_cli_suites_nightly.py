# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the nightly cli-suites runner's gate logic.

These cover the two failure classes a gate lane must never get wrong:
enumeration silently dropping a suite, and the gate waving through a state
it promises to gate on. All tests run against synthetic trees/results — no
cargo involved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from tools import cli_suites_nightly as lane


def write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def make_tree(tmp_path: Path, files: dict[str, str]) -> Path:
    tests_dir = tmp_path / "crates" / "cli" / "cli" / "tests"
    modules = []
    for name, source in files.items():
        if name in {"e2e", "dry_run"}:
            write(tests_dir / f"{name}.rs", source)
        else:
            write(tests_dir / "integration" / f"{name}.rs", source)
            modules.append(f'#[path = "integration/{name}.rs"]\nmod {name};')
    write(tests_dir / "integration.rs", "\n".join(modules))
    return tests_dir


def enumerate_tree(monkeypatch: pytest.MonkeyPatch, tests_dir: Path) -> list[str]:
    monkeypatch.setattr(lane, "TESTS_DIR", tests_dir)
    suites, _helpers = lane.enumerate_suites()
    return suites


@pytest.mark.parametrize(
    "profile,flags",
    [
        ("debug", []),
        ("release", ["--release"]),
        ("release_fat_lto", ["--profile", "release_fat_lto"]),
    ],
)
def test_cargo_profile_is_used_for_build_and_suite_commands(
    profile: str, flags: list[str]
) -> None:
    """Preserve each requested Cargo profile in the shared command constructor."""
    command = lane.cargo_test_base(profile, "full,declaration-retention-fixture")
    assert command[:2] == ["cargo", "test"]
    assert (
        command[command.index("--features") + 1] == "full,declaration-retention-fixture"
    )
    assert command[command.index("aiperf") + 1 : command.index("--features")] == flags


def test_default_run_features_enable_prepared_profile_request_suites(
    monkeypatch, tmp_path
):
    """Enumerated bench-support suites must have compiled tests by default."""
    monkeypatch.setattr(
        "sys.argv", ["cli_suites_nightly", "run", "--results-dir", str(tmp_path)]
    )
    commands = []

    def capture_run(args):
        commands.append(lane.cargo_test_base(args.profile, args.features))
        return 0

    monkeypatch.setattr(lane, "cmd_run", capture_run)
    assert lane.main() == 0
    assert len(commands) == 1
    command = commands[0]
    features = command[command.index("--features") + 1].split(",")
    assert {"full", "test-util", "bench-support"} <= set(features)


SERIAL_SOURCE = (
    f"#[test]\n{lane.SERIAL_MARKER}\nfn a() {{}}\n"
    f"#[tokio::test]\n{lane.SERIAL_MARKER}\nasync fn b() {{}}\n"
)
SERIAL_MEMBERS = ["alpha::a", "alpha::b"]
SERIAL_COMMAND = (
    "python3 tools/cargo_test_suites.py --suite alpha::a --suite alpha::b "
    "--test-threads 1 -- cargo test -p aiperf --test integration "
    "--locked --features test-util\n"
)


def mock_serial_executor(monkeypatch, output=SERIAL_COMMAND, status=0):
    def dry_run(command, **kwargs):
        assert command == [
            "make",
            "--no-print-directory",
            "--dry-run",
            "test-native-unit-timing-serial",
        ]
        assert kwargs["check"] is False
        return argparse.Namespace(returncode=status, stdout=output)

    monkeypatch.setattr(lane.subprocess, "run", dry_run)


class TestSerialOwnership:
    def test_complete_marked_compiled_members_have_a_hard_executor(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            lane, "TESTS_DIR", make_tree(tmp_path, {"alpha": SERIAL_SOURCE})
        )
        mock_serial_executor(monkeypatch)
        assert lane.is_serial_owned("alpha", SERIAL_MEMBERS)

    @pytest.mark.parametrize(
        "host,members,owned",
        [
            ("linux", SERIAL_MEMBERS, True),
            ("linux", ["alpha::a"], False),
            ("darwin", ["alpha::a"], True),
            ("win32", ["alpha::a"], True),
            ("win32", SERIAL_MEMBERS, False),
            ("unknown-host", ["alpha::a"], False),
        ],
    )
    def test_serial_membership_matches_only_provably_applicable_functions(
        self, tmp_path, monkeypatch, host, members, owned
    ):
        source = SERIAL_SOURCE.replace(
            "#[tokio::test]", '#[cfg(target_os = "linux")]\n#[tokio::test]'
        )
        monkeypatch.setattr(lane, "TESTS_DIR", make_tree(tmp_path, {"alpha": source}))
        monkeypatch.setattr(lane.sys, "platform", host)
        command = (
            SERIAL_COMMAND
            if host == "linux"
            else SERIAL_COMMAND.replace("--suite alpha::b ", "")
        )
        mock_serial_executor(monkeypatch, command)
        assert lane.is_serial_owned("alpha", members) is owned

    @pytest.mark.parametrize(
        "condition",
        [
            'feature = "missing"',
            'feature = "windows"',
            'not(target_os = "linux")',
            'any(windows, feature = "missing")',
        ],
    )
    def test_function_cfg_never_launders_missing_features_or_unknown_conditions(
        self, tmp_path, monkeypatch, condition
    ):
        source = SERIAL_SOURCE.replace(
            "#[tokio::test]", f"#[cfg({condition})]\n#[tokio::test]"
        )
        monkeypatch.setattr(lane, "TESTS_DIR", make_tree(tmp_path, {"alpha": source}))
        monkeypatch.setattr(lane.sys, "platform", "win32")
        mock_serial_executor(monkeypatch)
        assert not lane.is_serial_owned("alpha", ["alpha::a"])

    def test_unmarked_off_host_function_is_not_required_or_counted_as_compiled(
        self, tmp_path, monkeypatch
    ):
        source = SERIAL_SOURCE.replace(
            f"#[tokio::test]\n{lane.SERIAL_MARKER}",
            '#[cfg(target_os = "linux")]\n#[tokio::test]',
        )
        monkeypatch.setattr(lane, "TESTS_DIR", make_tree(tmp_path, {"alpha": source}))
        mock_serial_executor(
            monkeypatch, SERIAL_COMMAND.replace("--suite alpha::b ", "")
        )
        monkeypatch.setattr(lane.sys, "platform", "win32")
        assert lane.is_serial_owned("alpha", ["alpha::a"])
        monkeypatch.setattr(lane.sys, "platform", "linux")
        assert not lane.is_serial_owned("alpha", SERIAL_MEMBERS)

    @pytest.mark.parametrize(
        "members",
        [
            [],
            ["alpha::a"],
            ["alpha::a", "alpha::b", "alpha::c"],
            ["alpha::a", "alpha::a"],
            ["other::a", "other::b"],
        ],
    )
    def test_missing_extra_or_duplicate_compiled_members_fail(
        self, tmp_path, monkeypatch, members
    ):
        monkeypatch.setattr(
            lane, "TESTS_DIR", make_tree(tmp_path, {"alpha": SERIAL_SOURCE})
        )
        mock_serial_executor(monkeypatch)
        assert not lane.is_serial_owned("alpha", members)

    @pytest.mark.parametrize(
        "marker", ["", '#[ignore = "requires network"]', "#[ignore]"]
    )
    def test_partial_or_unrelated_ignore_ownership_fails(
        self, tmp_path, monkeypatch, marker
    ):
        source = SERIAL_SOURCE.replace(lane.SERIAL_MARKER, marker, 1)
        monkeypatch.setattr(lane, "TESTS_DIR", make_tree(tmp_path, {"alpha": source}))
        mock_serial_executor(monkeypatch)
        assert not lane.is_serial_owned("alpha", SERIAL_MEMBERS)

    @pytest.mark.parametrize(
        "command",
        [
            SERIAL_COMMAND.replace("--suite alpha::b", "--suite other::b"),
            SERIAL_COMMAND.replace("-p aiperf", "-p aiperf-engine"),
            SERIAL_COMMAND.replace("--test-threads 1", "--test-threads 16"),
            SERIAL_COMMAND.replace("--features test-util", "--features full"),
            SERIAL_COMMAND.replace("--test integration", "--lib"),
            SERIAL_COMMAND.replace("--test integration", "--test integration_other"),
            SERIAL_COMMAND.replace(
                "--features test-util", "--features test-util-other"
            ),
            SERIAL_COMMAND.replace("--test-threads 1", "--test-threads 1 --ignored"),
            SERIAL_COMMAND.replace("--locked", "--no-run --locked"),
            SERIAL_COMMAND.replace("--locked", "--locked -- --list"),
            f"printf '%s\\n' '{SERIAL_COMMAND.strip()}'\n",
        ],
    )
    def test_missing_or_wrong_hard_executor_fails(self, tmp_path, monkeypatch, command):
        monkeypatch.setattr(
            lane, "TESTS_DIR", make_tree(tmp_path, {"alpha": SERIAL_SOURCE})
        )
        mock_serial_executor(monkeypatch, command)
        assert not lane.is_serial_owned("alpha", SERIAL_MEMBERS)

    def test_failed_make_dry_run_is_not_ownership(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            lane, "TESTS_DIR", make_tree(tmp_path, {"alpha": SERIAL_SOURCE})
        )
        mock_serial_executor(monkeypatch, status=2)
        assert not lane.is_serial_owned("alpha", SERIAL_MEMBERS)

    @pytest.mark.parametrize(
        "status,verdict",
        [(0, lane.SERIAL_OWNED), (124, lane.VACUOUS), (1, lane.VACUOUS)],
    )
    def test_zero_execution_is_never_a_pass_or_forced_ignore(
        self, tmp_path, monkeypatch, status, verdict
    ):
        monkeypatch.setattr(
            lane, "TESTS_DIR", make_tree(tmp_path, {"alpha": SERIAL_SOURCE})
        )
        mock_serial_executor(monkeypatch)
        logs = tmp_path / "logs"
        logs.mkdir()
        calls = []

        class Snapshot:
            def environment(self):
                return {"PINNED": "same-owner"}

        def command(argv, **kwargs):
            calls.append(argv)
            assert kwargs["env"] == {"PINNED": "same-owner"}
            assert "--include-ignored" not in argv and "--ignored" not in argv
            if "--list" in argv:
                kwargs["stdout"].write(b"alpha::a: test\nalpha::b: test\n")
                return 0
            kwargs["stdout"].write(
                b"test result: ok. 0 passed; 0 failed; 2 ignored; 0 measured; 0 filtered out; finished in 0.00s\n"
            )
            return status

        monkeypatch.setattr(lane, "run_command", command)
        args = argparse.Namespace(
            profile="debug", features="full,test-util", threads=2, timeout=5
        )
        results = {}
        assert (
            lane._run_suites(args, ["alpha"], tmp_path, logs, results, Snapshot()) == 0
        )
        result = results["alpha"]
        assert result.verdict == verdict and result.verdict != lane.PASS
        assert result.passed == result.failed == result.measured == 0
        assert result.serial_tests == (SERIAL_MEMBERS if status == 0 else [])
        assert len(calls) == 2
        if status == 0:
            assert "not executed here" in result.note
        if status == 124:
            assert "timeout" in result.note

    @pytest.mark.parametrize(
        "override",
        [
            {"serial_tests": []},
            {"serial_tests": ["alpha::a"]},
            {"serial_tests": None},
            {"ignored": 0},
            {"exit_code": 124},
            {"passed": 1},
            {"verdict": lane.PASS},
        ],
    )
    def test_gate_rejects_incomplete_or_forged_serial_result(
        self, tmp_path, monkeypatch, override
    ):
        mock_serial_executor(monkeypatch)
        result = {
            "suite": "alpha",
            "verdict": lane.SERIAL_OWNED,
            "ignored": 2,
            "exit_code": 0,
            "serial_tests": SERIAL_MEMBERS,
        } | override
        assert (
            run_gate(
                monkeypatch,
                tmp_path,
                tree={"alpha": SERIAL_SOURCE},
                results={"alpha": result},
            )
            == 1
        )

    def test_gate_reports_verified_serial_ownership_without_a_pass(
        self, tmp_path, monkeypatch, capsys
    ):
        mock_serial_executor(monkeypatch)
        result = {
            "suite": "alpha",
            "verdict": lane.SERIAL_OWNED,
            "ignored": 2,
            "exit_code": 0,
            "serial_tests": SERIAL_MEMBERS,
        }
        assert (
            run_gate(
                monkeypatch,
                tmp_path,
                tree={"alpha": SERIAL_SOURCE},
                results={"alpha": result},
            )
            == 0
        )
        report = capsys.readouterr().out
        assert "SERIAL-OWNED" in report
        assert "pass: 0" in report
        assert "serial-owned (not executed here): 1" in report


class TestEnumerate:
    def test_registered_modules_keep_logical_names(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tests_dir = make_tree(
            tmp_path,
            {
                "dry_run": "",
                "alpha": "#[test] fn a() {}",
                "beta": "#[test] fn b() {}",
            },
        )
        write(tests_dir / "integration" / "common.rs", "pub fn helper() {}")
        monkeypatch.setattr(lane, "TESTS_DIR", tests_dir)
        assert lane.enumerate_suites() == (["alpha", "beta", "dry_run"], ["common"])

    def test_helper_does_not_hide_same_named_suite(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tests_dir = make_tree(
            tmp_path, {"dry_run": "mod alpha;", "alpha": "#[test] fn a() {}"}
        )
        assert enumerate_tree(monkeypatch, tests_dir) == ["alpha", "dry_run"]

    def test_externally_owned_suite_is_reported_never_enumerated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # e2e is owned by the sharded e2e lane (rust-e2e-tests.yml): a
        # single-job sweep cannot fit a hosted runner, so this lane reports
        # the ownership instead of recording a nightly wedge.
        tests_dir = make_tree(
            tmp_path,
            {"e2e": "", "alpha": "#[test] fn a() {}", "beta": "#[test] fn b() {}"},
        )
        monkeypatch.setattr(lane, "TESTS_DIR", tests_dir)
        assert lane.enumerate_suites() == (["alpha", "beta"], [])
        notes = lane.external_ownership_notes()
        assert len(notes) == 1
        assert "e2e" in notes[0] and "not PASS" in notes[0]
        assert lane.external_ownership_notes() == [
            note for note in lane.exclusion_notes() if "e2e" in note
        ]

    def test_external_ownership_note_requires_the_entrypoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Without crates/cli/tests/e2e.rs there is no suite to report.
        monkeypatch.setattr(
            lane, "TESTS_DIR", make_tree(tmp_path, {"alpha": "#[test] fn a() {}"})
        )
        assert lane.external_ownership_notes() == []

    def test_enumerate_stderr_carries_the_external_ownership_note(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        # The ownership guarantee must reach the lane's actual output, not
        # just exist as a helper: swapping exclusion_notes() for
        # platform_exclusion_notes() in cmd_enumerate must fail here.
        monkeypatch.setattr(
            lane,
            "TESTS_DIR",
            make_tree(tmp_path, {"e2e": "", "alpha": "#[test] fn a() {}"}),
        )
        assert lane.cmd_enumerate(argparse.Namespace()) == 0
        err = capsys.readouterr().err
        assert "not executed here (not PASS): e2e is owned by" in err

    @pytest.mark.parametrize("before_path", [True, False])
    def test_feature_gated_module_remains_enumerated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before_path: bool
    ) -> None:
        tests_dir = make_tree(tmp_path, {"optional": "#[test] fn a() {}"})
        entrypoint = tests_dir / "integration.rs"
        cfg = '#[cfg(feature = "optional")]\n'
        path = '#[path = "integration/optional.rs"]\n'
        entrypoint.write_text(
            (cfg + path if before_path else path + cfg) + "mod optional;\n"
        )
        assert enumerate_tree(monkeypatch, tests_dir) == ["optional"]

    def test_shared_binary_filter_does_not_match_suffix_modules(self) -> None:
        listing = (
            "validate::a: test\nconfig_validate::b: test\nvalidate::nested::c: test\n"
        )
        assert lane.suite_selector("validate", listing) == [
            "--test",
            "integration",
            "--",
            "--exact",
            "validate::a",
            "validate::nested::c",
        ]

    def test_empty_suite_cannot_run_the_entire_binary(self) -> None:
        with pytest.raises(ValueError, match="no compiled tests"):
            lane.suite_selector("missing", "validate::a: test\n")

    @pytest.mark.parametrize("suite", ["e2e", "dry_run"])
    def test_existing_entrypoints_keep_target_names(self, suite: str) -> None:
        assert lane.suite_selector(suite, "") == ["--test", suite, "--"]


class TestPlatformEnumeration:
    @pytest.mark.parametrize("before_path", [True, False])
    @pytest.mark.parametrize(
        "host,condition,available",
        [
            ("linux", "windows", False),
            ("darwin", "windows", False),
            ("win32", "windows", True),
            ("linux", "unix", True),
            ("darwin", "unix", True),
            ("win32", "unix", False),
            ("linux", 'target_os = "linux"', True),
            ("darwin", 'target_os = "linux"', False),
            ("linux", 'target_os = "macos"', False),
            ("darwin", 'target_os = "macos"', True),
        ],
    )
    def test_positive_platform_cfgs_define_host_membership(
        self, tmp_path, monkeypatch, host, condition, available, before_path
    ):
        tree = make_tree(tmp_path, {"optional": "#[test]\nfn works() {}\n"})
        cfg = f'#[cfg(all(feature = "test-util", {condition}))]\n'
        path = '#[path = "integration/optional.rs"]\n'
        write(
            tree / "integration.rs",
            (cfg + path if before_path else path + cfg) + "mod optional;\n",
        )
        monkeypatch.setattr(lane, "TESTS_DIR", tree)
        monkeypatch.setattr(lane.sys, "platform", host)
        assert lane.enumerate_suites() == (["optional"] if available else [], [])
        notes = lane.platform_exclusion_notes()
        assert bool(notes) is not available
        if notes:
            assert "not executed" in notes[0] and "not PASS" in notes[0]

    @pytest.mark.parametrize(
        "condition",
        [
            'feature = "windows"',
            'feature = "missing"',
            "not(windows)",
            'any(windows, feature = "test-util")',
            'all(any(windows, unix), feature = "missing")',
            'all(feature = "windows", feature = "missing")',
        ],
    )
    def test_feature_and_unfamiliar_cfgs_never_excuse_zero_members(
        self, tmp_path, monkeypatch, condition
    ):
        tree = make_tree(tmp_path, {"optional": "#[test]\nfn works() {}\n"})
        write(
            tree / "integration.rs",
            f'#[cfg({condition})]\n#[path = "integration/optional.rs"]\nmod optional;\n',
        )
        monkeypatch.setattr(lane, "TESTS_DIR", tree)
        monkeypatch.setattr(lane.sys, "platform", "linux")
        assert lane.enumerate_suites() == (["optional"], [])
        assert lane.platform_exclusion_notes() == []

    def test_unknown_host_does_not_infer_platform_exemptions(
        self, tmp_path, monkeypatch
    ):
        tree = make_tree(tmp_path, {"optional": "#[test]\nfn works() {}\n"})
        write(
            tree / "integration.rs",
            '#[cfg(windows)]\n#[path = "integration/optional.rs"]\nmod optional;\n',
        )
        monkeypatch.setattr(lane, "TESTS_DIR", tree)
        monkeypatch.setattr(lane.sys, "platform", "unknown-host")
        assert lane.enumerate_suites() == (["optional"], [])
        assert lane.platform_exclusion_notes() == []

    @pytest.mark.parametrize("host,expected", [("linux", 0), ("win32", 1)])
    def test_gate_requires_every_applicable_platform_suite(
        self, tmp_path, monkeypatch, capsys, host, expected
    ):
        tree = make_tree(
            tmp_path,
            {
                "alpha": "#[test]\nfn works() {}\n",
                "windows_job": "#[test]\nfn works() {}\n",
            },
        )
        registration = tree / "integration.rs"
        write(
            registration,
            '#[path = "integration/alpha.rs"]\nmod alpha;\n#[cfg(all(feature = "test-util", windows))]\n#[path = "integration/windows_job.rs"]\nmod windows_job;\n',
        )
        monkeypatch.setattr(lane, "TESTS_DIR", tree)
        monkeypatch.setattr(lane.sys, "platform", host)
        results = tmp_path / "results"
        write(results / "results.json", json.dumps({"alpha": passing("alpha")}))
        assert (
            lane.cmd_gate(
                argparse.Namespace(results_dir=results, allow_incomplete=False)
            )
            == expected
        )
        report = capsys.readouterr().out
        if host == "linux":
            assert "not executed on linux (not PASS): windows_job" in report
            assert "| `windows_job` | PASS" not in report
        else:
            assert "windows_job" in report and "incomplete run" in report


class TestPartitionSuites:
    def test_suites_round_robin_over_every_shard(self) -> None:
        shards = lane.partition_suites(["alpha", "beta", "delta", "gamma"], 3)
        assert shards == [
            ("batch-1", ["alpha", "gamma"]),
            ("batch-2", ["beta"]),
            ("batch-3", ["delta"]),
        ]

    def test_round_robin_is_deterministic_and_covering(self) -> None:
        suites = [f"s{i:02d}" for i in range(10)]
        shards = lane.partition_suites(suites, 4)
        assert [name for name, _members in shards] == [
            "batch-1",
            "batch-2",
            "batch-3",
            "batch-4",
        ]
        assert shards[0][1] == ["s00", "s04", "s08"]
        assert shards[1][1] == ["s01", "s05", "s09"]
        assert shards[2][1] == ["s02", "s06"]
        assert shards[3][1] == ["s03", "s07"]
        assigned = [suite for _name, members in shards for suite in members]
        assert sorted(assigned) == suites
        assert lane.partition_suites(suites, 4) == shards  # pure function

    def test_empty_batch_shards_are_omitted(self) -> None:
        # An empty shard would run with `--only ""` — the full sweep.
        shards = lane.partition_suites(["alpha", "beta"], 5)
        assert shards == [("batch-1", ["alpha"]), ("batch-2", ["beta"])]

    def test_count_matching_the_suite_count_gives_singleton_shards(self) -> None:
        shards = lane.partition_suites(["alpha", "beta"], 2)
        assert shards == [("batch-1", ["alpha"]), ("batch-2", ["beta"])]

    @pytest.mark.parametrize("count", [0, -1])
    def test_count_below_one_is_an_error(self, count: int) -> None:
        with pytest.raises(ValueError, match=">= 1"):
            lane.partition_suites(["alpha"], count)

    def test_count_of_one_yields_a_single_batch_shard(self) -> None:
        assert lane.partition_suites(["alpha", "beta"], 1) == [
            ("batch-1", ["alpha", "beta"])
        ]


class TestShards:
    def test_matrix_json_covers_the_enumeration(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        # The externally owned e2e entrypoint is in the tree but must never
        # reach the matrix — it is owned by rust-e2e-tests.yml.
        tests_dir = make_tree(
            tmp_path,
            {
                "e2e": "",
                "alpha": "#[test] fn a() {}",
                "beta": "#[test] fn b() {}",
                "gamma": "#[test] fn c() {}",
            },
        )
        monkeypatch.setattr(lane, "TESTS_DIR", tests_dir)
        args = argparse.Namespace(count=3, batch_size=3, max_batches=None)
        assert lane.cmd_shards(args) == 0
        captured = capsys.readouterr()
        matrix = json.loads(captured.out)
        entries = matrix["include"]
        assert entries[0] == {"name": "batch-1", "only": "alpha", "batches": 1}
        assigned = sorted(
            suite for entry in entries for suite in entry["only"].split(",")
        )
        assert assigned == ["alpha", "beta", "gamma"]
        assert "3" in captured.err  # shard-count audit line

    def test_matrix_entries_carry_batch_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        # The workflow's static batch steps guard on this count.
        tests_dir = make_tree(
            tmp_path,
            {
                "e2e": "",
                **{f"suite{i}": "#[test] fn a() {}" for i in range(7)},
            },
        )
        monkeypatch.setattr(lane, "TESTS_DIR", tests_dir)
        args = argparse.Namespace(count=2, batch_size=2, max_batches=None)
        assert lane.cmd_shards(args) == 0
        matrix = json.loads(capsys.readouterr().out)
        for entry in matrix["include"]:
            members = entry["only"].split(",")
            assert entry["batches"] == -(-len(members) // 2)

    def test_invalid_count_fails_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        monkeypatch.setattr(
            lane, "TESTS_DIR", make_tree(tmp_path, {"alpha": "#[test] fn a() {}"})
        )
        assert (
            lane.cmd_shards(argparse.Namespace(count=0, batch_size=3, max_batches=None))
            == 2
        )
        assert "error" in capsys.readouterr().err

    def test_overlapping_partition_is_rejected_without_matrix_output(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        monkeypatch.setattr(
            lane,
            "TESTS_DIR",
            make_tree(
                tmp_path, {"alpha": "#[test] fn a() {}", "beta": "#[test] fn b() {}"}
            ),
        )
        monkeypatch.setattr(
            lane,
            "partition_suites",
            lambda suites, count: [
                ("batch-1", ["alpha", "beta"]),
                ("batch-2", ["beta"]),
            ],
        )
        assert (
            lane.cmd_shards(argparse.Namespace(count=2, batch_size=3, max_batches=None))
            == 2
        )
        captured = capsys.readouterr()
        assert captured.out == ""  # no matrix reaches the workflow
        assert "exact cover" in captured.err

    def test_incomplete_partition_is_rejected_without_matrix_output(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        monkeypatch.setattr(
            lane,
            "TESTS_DIR",
            make_tree(
                tmp_path, {"alpha": "#[test] fn a() {}", "beta": "#[test] fn b() {}"}
            ),
        )
        monkeypatch.setattr(
            lane, "partition_suites", lambda suites, count: [("batch-1", ["alpha"])]
        )
        assert (
            lane.cmd_shards(argparse.Namespace(count=1, batch_size=3, max_batches=None))
            == 2
        )
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "exact cover" in captured.err

    def test_over_capacity_shard_fails_without_matrix_output(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        # The workflow's static batch steps are a hard per-shard cap: a shard
        # that outgrows them must fail at plan time with the shard named,
        # not run short and leave suites for the merge gate to find.
        tests_dir = make_tree(
            tmp_path,
            {
                "e2e": "",
                **{f"suite{i}": "#[test] fn a() {}" for i in range(8)},
            },
        )
        monkeypatch.setattr(lane, "TESTS_DIR", tests_dir)
        # 8 suites over 3 batch shards -> 3/3/2 suites -> 2/2/1 batches
        # at batch-size 2; a one-step workflow could not run the 2nd batch.
        args = argparse.Namespace(count=3, batch_size=2, max_batches=1)
        assert lane.cmd_shards(args) == 2
        captured = capsys.readouterr()
        assert captured.out == ""  # no matrix reaches the workflow
        assert "batch-1 needs 2" in captured.err
        assert "1 static batch steps" in captured.err

    def test_max_batches_at_capacity_passes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        tests_dir = make_tree(
            tmp_path,
            {
                "e2e": "",
                **{f"suite{i}": "#[test] fn a() {}" for i in range(8)},
            },
        )
        monkeypatch.setattr(lane, "TESTS_DIR", tests_dir)
        args = argparse.Namespace(count=3, batch_size=2, max_batches=2)
        assert lane.cmd_shards(args) == 0
        assert json.loads(capsys.readouterr().out)["include"]


def write_shard(results_dir: Path, results: dict[str, dict]) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    write(results_dir / "results.json", json.dumps(results) + "\n")
    return results_dir


def run_merge(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    tree: dict[str, str],
    shards: list[Path],
) -> tuple[int, Path]:
    monkeypatch.setattr(lane, "TESTS_DIR", make_tree(tmp_path, tree))
    results_dir = tmp_path / "merged"
    args = argparse.Namespace(inputs=shards, results_dir=results_dir)
    return lane.cmd_merge(args), results_dir


class TestSelectPending:
    """The --batch resume selection: per-batch workflow steps run
    only suites with no recorded result, in enumeration order, capped at N."""

    @staticmethod
    def results(*suites: str) -> dict[str, lane.SuiteResult]:
        return {
            suite: lane.SuiteResult(suite=suite, verdict=lane.PASS) for suite in suites
        }

    def test_no_batch_returns_all_pending(self) -> None:
        suites = ["alpha", "beta", "gamma"]
        assert lane._select_pending(suites, self.results(), None) == suites

    def test_recorded_suites_are_skipped_in_order(self) -> None:
        suites = ["alpha", "beta", "gamma", "delta"]
        pending = lane._select_pending(suites, self.results("beta"), None)
        assert pending == ["alpha", "gamma", "delta"]

    def test_batch_caps_the_pending_prefix(self) -> None:
        suites = ["alpha", "beta", "gamma", "delta"]
        pending = lane._select_pending(suites, self.results("alpha"), 2)
        assert pending == ["beta", "gamma"]

    def test_batch_with_everything_recorded_is_empty(self) -> None:
        suites = ["alpha", "beta"]
        assert lane._select_pending(suites, self.results("alpha", "beta"), 3) == []


class TestMerge:
    TREE = {
        "alpha": "#[test]\nfn a() {}\n",
        "beta": "#[test]\nfn b() {}\n",
        "gamma": "#[test]\nfn c() {}\n",
    }

    def test_disjoint_shards_union_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shard_a = write_shard(tmp_path / "a", {"alpha": passing("alpha")})
        shard_b = write_shard(
            tmp_path / "b", {"beta": failing("beta"), "gamma": passing("gamma")}
        )
        status, results_dir = run_merge(
            monkeypatch, tmp_path, tree=self.TREE, shards=[shard_a, shard_b]
        )
        assert status == 0
        merged = json.loads((results_dir / "results.json").read_text(encoding="utf-8"))
        assert sorted(merged) == ["alpha", "beta", "gamma"]
        assert merged["beta"]["failed"] == 2

    def test_missing_shard_payload_fails_but_writes_partial_union(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shard_a = write_shard(tmp_path / "a", {"alpha": passing("alpha")})
        status, results_dir = run_merge(
            monkeypatch,
            tmp_path,
            tree=self.TREE,
            shards=[shard_a, tmp_path / "dead-shard"],
        )
        assert status == 1
        merged = json.loads((results_dir / "results.json").read_text(encoding="utf-8"))
        assert sorted(merged) == ["alpha"]

    def test_duplicate_suite_across_shards_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shard_a = write_shard(tmp_path / "a", {"alpha": passing("alpha")})
        shard_b = write_shard(tmp_path / "b", {"alpha": passing("alpha", passed=1)})
        status, _results_dir = run_merge(
            monkeypatch, tmp_path, tree=self.TREE, shards=[shard_a, shard_b]
        )
        assert status == 1

    def test_result_outside_the_enumeration_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shard_a = write_shard(tmp_path / "a", {"ghost": passing("ghost")})
        status, _results_dir = run_merge(
            monkeypatch, tmp_path, tree=self.TREE, shards=[shard_a]
        )
        assert status == 1

    def test_corrupt_shard_payload_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shard_a = tmp_path / "a"
        shard_a.mkdir()
        write(shard_a / "results.json", '{"alpha": {"suite": "alp')
        status, _results_dir = run_merge(
            monkeypatch, tmp_path, tree=self.TREE, shards=[shard_a]
        )
        assert status == 1

    def test_merged_results_feed_the_full_sweep_gate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The lane's completeness proof: a merged union covering the whole
        # enumeration passes the non---allow-incomplete gate; one shard's
        # worth of missing suites fails it as an incomplete run.
        complete_a = write_shard(tmp_path / "ca", {"alpha": passing("alpha")})
        complete_b = write_shard(
            tmp_path / "cb", {"beta": passing("beta"), "gamma": passing("gamma")}
        )
        tests_dir = make_tree(tmp_path, self.TREE)
        monkeypatch.setattr(lane, "TESTS_DIR", tests_dir)
        merged_dir = tmp_path / "merged"
        assert (
            lane.cmd_merge(
                argparse.Namespace(
                    inputs=[complete_a, complete_b], results_dir=merged_dir
                )
            )
            == 0
        )
        gate_args = argparse.Namespace(results_dir=merged_dir, allow_incomplete=False)
        assert lane.cmd_gate(gate_args) == 0

        partial = write_shard(tmp_path / "pa", {"alpha": passing("alpha")})
        partial_dir = tmp_path / "merged-partial"
        assert (
            lane.cmd_merge(
                argparse.Namespace(inputs=[partial], results_dir=partial_dir)
            )
            == 0
        )
        assert (
            lane.cmd_gate(
                argparse.Namespace(results_dir=partial_dir, allow_incomplete=False)
            )
            == 1
        )


def run_listed_suites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    listing_status: int,
    listing: str,
    suites: list[str],
) -> tuple[int, dict[str, lane.SuiteResult], list[list[str]]]:
    args = argparse.Namespace(profile="debug", features="", threads=2, timeout=5)
    logs = tmp_path / "logs"
    logs.mkdir()
    calls: list[list[str]] = []

    class Snapshot:
        def environment(self) -> dict[str, str]:
            return {}

    def command(cmd: list[str], **kwargs) -> int:
        calls.append(cmd)
        if "--list" in cmd:
            kwargs["stdout"].write(listing.encode())
            return listing_status
        kwargs["stdout"].write(
            b"test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s\n"
        )
        return 0

    monkeypatch.setattr(lane, "run_command", command)
    results: dict[str, lane.SuiteResult] = {}
    status = lane._run_suites(args, suites, tmp_path, logs, results, Snapshot())
    return status, results, calls


@pytest.mark.parametrize(
    "listing_status, listing, verdict",
    [
        (0, "config_validate::other: test\n", lane.VACUOUS),
        (101, "listing failed", lane.ERROR),
    ],
)
def test_invalid_shared_suite_listing_never_executes_tests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    listing_status: int,
    listing: str,
    verdict: str,
) -> None:
    status, results, calls = run_listed_suites(
        tmp_path, monkeypatch, listing_status, listing, ["validate"]
    )
    assert status == 0
    assert results["validate"].verdict == verdict
    assert len(calls) == 1
    assert "--list" in calls[0]


def test_shared_suite_runs_only_exact_listed_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    status, results, calls = run_listed_suites(
        tmp_path,
        monkeypatch,
        0,
        "validate::works: test\nconfig_validate::other: test\n",
        ["validate"],
    )
    assert status == 0
    assert results["validate"].verdict == lane.PASS
    assert len(calls) == 2
    assert calls[-1][-3:] == ["--exact", "validate::works", "--test-threads=2"]


def test_listing_failure_preserves_independent_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    status, results, calls = run_listed_suites(
        tmp_path, monkeypatch, 101, "listing failed", ["validate", "e2e", "dry_run"]
    )
    assert status == 0
    assert results["validate"].verdict == lane.ERROR
    assert results["e2e"].verdict == lane.PASS
    assert results["dry_run"].verdict == lane.PASS
    assert len(calls) == 3


@pytest.mark.parametrize("listing_status", [130, 143])
def test_listing_cancellation_stops_before_running_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing_status: int
) -> None:
    status, _results, calls = run_listed_suites(
        tmp_path,
        monkeypatch,
        listing_status,
        "cancelled",
        ["validate", "e2e", "dry_run"],
    )
    assert status == listing_status
    assert len(calls) == 1
    assert "--list" in calls[0]


def run_gate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    tree: dict[str, str],
    results: dict[str, dict] | None,
    allow_incomplete: bool = False,
) -> int:
    tests_dir = make_tree(tmp_path, tree)
    monkeypatch.setattr(lane, "TESTS_DIR", tests_dir)
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    if results is not None:
        write(
            results_dir / "results.json",
            json.dumps(results) + "\n",
        )
    args = argparse.Namespace(
        results_dir=results_dir,
        allow_incomplete=allow_incomplete,
    )
    return lane.cmd_gate(args)


def passing(suite: str, passed: int = 3) -> dict:
    return {
        "suite": suite,
        "verdict": lane.PASS,
        "passed": passed,
        "exit_code": 0,
    }


def failing(suite: str) -> dict:
    return {
        "suite": suite,
        "verdict": lane.FAIL,
        "passed": 1,
        "failed": 2,
        "exit_code": 101,
    }


class TestGate:
    TREE = {
        "alpha": "#[test]\nfn a() {}\n",
        "beta": "#[test]\nfn b() {}\n",
    }

    def test_failing_suite_gates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        # No known-failures manifest: a red suite is a failing gate, full stop.
        exit_code = run_gate(
            monkeypatch,
            tmp_path,
            tree=self.TREE,
            results={"alpha": passing("alpha"), "beta": failing("beta")},
        )
        assert exit_code == 1
        assert "| `beta` | FAIL |" in capsys.readouterr().out

    def test_report_file_carries_the_external_ownership_note(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # report.md is the artifact carrying the honesty guarantee: the
        # externally-owned note must be IN the written report, so swapping
        # exclusion_notes() for platform_exclusion_notes() in cmd_gate
        # fails here even when every check is green.
        exit_code = run_gate(
            monkeypatch,
            tmp_path,
            tree={**self.TREE, "e2e": ""},
            results={"alpha": passing("alpha"), "beta": passing("beta")},
        )
        assert exit_code == 0
        report = (tmp_path / "results" / "report.md").read_text(encoding="utf-8")
        assert "- not executed here (not PASS): e2e is owned by" in report

    def test_red_suite_with_zero_executions_gates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        # A suite wedged at the per-suite timeout before any libtest summary
        # (the e2e shard's 3600s wedge) is zero coverage AND red: it gates as
        # FAIL. There is no manifest line to hide either fact behind.
        wedged = {
            "suite": "beta",
            "verdict": lane.TIMEOUT,
            "passed": 0,
            "failed": 0,
            "ignored": 0,
            "measured": 0,
            "exit_code": None,
        }
        result = run_gate(
            monkeypatch,
            tmp_path,
            tree=self.TREE,
            results={"alpha": passing("alpha"), "beta": wedged},
        )
        assert result == 1
        out = capsys.readouterr().out
        assert "FAIL" in out

    @pytest.mark.parametrize("ignored", [0, 2])
    def test_vacuous_suite_rederived_from_zero_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ignored: int
    ) -> None:
        # A stale or hand-edited results.json claiming PASS with zero
        # executed tests must still gate.
        vacuous = {
            "suite": "beta",
            "verdict": lane.PASS,
            "passed": 0,
            "failed": 0,
            "ignored": ignored,
            "measured": 0,
            "exit_code": 0,
        }
        exit_code = run_gate(
            monkeypatch,
            tmp_path,
            tree=self.TREE,
            results={"alpha": passing("alpha"), "beta": vacuous},
        )
        assert exit_code == 1

    def test_missing_results_json_fails_clean(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        exit_code = run_gate(
            monkeypatch,
            tmp_path,
            tree=self.TREE,
            results=None,
        )
        assert exit_code == 1
        assert "does not exist" in capsys.readouterr().err

    def test_corrupt_results_json_fails_clean(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        tests_dir = make_tree(tmp_path, self.TREE)
        monkeypatch.setattr(lane, "TESTS_DIR", tests_dir)
        results_dir = tmp_path / "results"
        # A kill mid-write_text leaves a truncated payload behind.
        write(results_dir / "results.json", '{"alpha": {"suite": "alp')
        args = argparse.Namespace(results_dir=results_dir, allow_incomplete=False)
        assert lane.cmd_gate(args) == 1
        assert "corrupt" in capsys.readouterr().err

    def test_non_object_results_json_fails_clean(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        # A syntactically valid payload whose top level is not an object
        # (a list, null, a scalar) is the same failure class as a truncated
        # write: the corrupt diagnostic, not an AttributeError traceback
        # from raw.items().
        tests_dir = make_tree(tmp_path, self.TREE)
        monkeypatch.setattr(lane, "TESTS_DIR", tests_dir)
        results_dir = tmp_path / "results"
        write(results_dir / "results.json", "[]\n")
        args = argparse.Namespace(results_dir=results_dir, allow_incomplete=False)
        assert lane.cmd_gate(args) == 1
        captured = capsys.readouterr()
        assert "corrupt" in captured.err
        assert "AttributeError" not in captured.err

    def test_enumerated_suite_without_result_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exit_code = run_gate(
            monkeypatch,
            tmp_path,
            tree=self.TREE,
            results={"alpha": passing("alpha")},
        )
        assert exit_code == 1

    def test_allow_incomplete_skips_unrun_suites(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        # Scoped secondary passes (the nightly lane's declaration-retention
        # fixture pass) run a --only subset by design: the flag
        # relaxes ONLY the incomplete-run check for them.
        exit_code = run_gate(
            monkeypatch,
            tmp_path,
            tree=self.TREE,
            results={"alpha": passing("alpha")},
            allow_incomplete=True,
        )
        assert exit_code == 0
        assert "incomplete run" not in capsys.readouterr().out

    def test_allow_incomplete_still_gates_failures(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        # The flag never waves a FAILURE through: a failing suite in the
        # scoped results still gates.
        exit_code = run_gate(
            monkeypatch,
            tmp_path,
            tree=self.TREE,
            results={"alpha": failing("alpha")},
            allow_incomplete=True,
        )
        assert exit_code == 1
        assert "FAIL" in capsys.readouterr().out


@pytest.mark.parametrize(
    "only,expected",
    [
        ("", ["--tests"]),
        ("alpha", ["--test", "integration"]),
        ("beta,alpha", ["--test", "integration"]),
        ("dry_run,alpha", ["--test", "dry_run", "--test", "integration"]),
    ],
)
def test_scoped_nightly_producer_builds_only_selected_suites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, only: str, expected: list[str]
) -> None:
    """Scope producer targets before any Cargo/freshness operation begins."""
    monkeypatch.setattr(
        lane,
        "TESTS_DIR",
        make_tree(
            tmp_path,
            {
                "alpha": "#[test]\nfn a() {}\n",
                "beta": "#[test]\nfn b() {}\n",
                "dry_run": "#[test]\nfn d() {}\n",
            },
        ),
    )
    seen: list[str] = []

    def capture(command: list[str], *, cwd: Path) -> None:
        """Capture the actual producer argv without entering a build gate."""
        assert cwd == lane.REPO_ROOT
        seen.extend(command)
        raise RuntimeError("producer captured")

    monkeypatch.setattr(lane, "BuildInputGate", capture)
    args = argparse.Namespace(
        only=only,
        results_dir=tmp_path / "results",
        profile="release_fat_lto",
        features="full,declaration-retention-fixture",
        batch=None,
    )
    with pytest.raises(RuntimeError, match="producer captured"):
        lane.cmd_run(args)
    start = seen.index("--test" if only else "--tests")
    assert seen[start : seen.index("--no-run")] == expected
    assert seen[seen.index("--profile") + 1] == "release_fat_lto"
    assert seen[seen.index("--features") + 1] == "full,declaration-retention-fixture"


class TestRun:
    TREE = {"alpha": "#[test]\nfn a() {}\n", "beta": "#[test]\nfn b() {}\n"}

    def test_run_stderr_carries_the_external_ownership_note(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        # The ownership guarantee must reach the run lane's log: swapping
        # exclusion_notes() for platform_exclusion_notes() in cmd_run must
        # fail here. The build gate is stubbed to stop before any cargo work.
        monkeypatch.setattr(
            lane,
            "TESTS_DIR",
            make_tree(tmp_path, {"e2e": "", "alpha": "#[test]\nfn a() {}\n"}),
        )

        def stop_before_build(command: list[str], *, cwd: Path) -> None:
            raise RuntimeError("stop before build")

        monkeypatch.setattr(lane, "BuildInputGate", stop_before_build)
        args = argparse.Namespace(
            only="",
            results_dir=tmp_path / "results",
            profile="debug",
            features="",
            threads=1,
            timeout=30,
            batch=None,
        )
        with pytest.raises(RuntimeError, match="stop before build"):
            lane.cmd_run(args)
        err = capsys.readouterr().err
        assert "not executed here (not PASS): e2e is owned by" in err

    def test_only_naming_an_externally_owned_suite_says_so(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        # `--only e2e` is not an unknown-suite typo: the error must name the
        # external ownership instead of reporting the suite as unknown.
        monkeypatch.setattr(
            lane,
            "TESTS_DIR",
            make_tree(tmp_path, {"e2e": "", "alpha": "#[test]\nfn a() {}\n"}),
        )
        args = argparse.Namespace(
            only="e2e",
            results_dir=tmp_path / "results",
            profile="debug",
            features="",
            threads=1,
            timeout=30,
            batch=None,
        )
        assert lane.cmd_run(args) == 2
        err = capsys.readouterr().err
        assert "externally owned" in err
        assert "unknown suites" not in err

    @pytest.mark.parametrize("ignored", [0, 2])
    def test_wedged_all_zero_suite_keeps_timeout_and_vacuous_notes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ignored: int
    ) -> None:
        # A suite that prints an all-zero summary then wedges in teardown is
        # VACUOUS (stricter than FAIL), and the row must keep BOTH facts:
        # the per-suite-timeout note and the executed-0-tests note.
        tests_dir = make_tree(tmp_path, self.TREE)
        monkeypatch.setattr(lane, "TESTS_DIR", tests_dir)
        results_dir = tmp_path / "results"

        calls: list[list[str]] = []
        owners: list[object] = []
        gates: list[object] = []
        order: list[str] = []

        class InputGate:
            def __init__(self, command: list[str], *, cwd: Path) -> None:
                self.command = command
                self.token = object()
                self.aborted = False
                gates.append(self)

            def __enter__(self) -> InputGate:
                order.append("gate-enter")
                return self

            def __exit__(self, *_args: object) -> None:
                order.append("gate-exit")

            def producer_completed(self, log: Path, status: int) -> object:
                assert status == 0 and log.is_file()
                order.append("producer-verdict")
                return self.token

            def abort(self) -> None:
                self.aborted = True

        def provenance(
            command: list[str], *, freshness_gate=None, **_kwargs: object
        ) -> dict:
            if freshness_gate is not None:
                assert freshness_gate is gates[0].token
            return {
                "producer_argv": command,
                "cwd": str(lane.REPO_ROOT),
                "observed_head": "fixture",
                "observed_worktree": "clean",
                "cargo_lock_sha256": "fixture-lock",
                "build_input_freshness": freshness_gate,
            }

        def command(cmd: list[str], **kwargs: object) -> int:
            calls.append(cmd)
            if "--no-run" in cmd:
                artifact = {
                    "reason": "compiler-artifact",
                    "target": {"name": "aiperf", "kind": ["bin"]},
                    "profile": {"test": False},
                    "executable": "/producer/debug/aiperf",
                }
                kwargs["stdout"].write(
                    (
                        json.dumps(artifact)
                        + '\n{"reason":"build-finished","success":true}\n'
                    ).encode()
                )
                return 0
            assert kwargs["env"] == {"PINNED": "same-owner"}
            if "--list" in cmd:
                kwargs["stdout"].write(b"alpha::a: test\nbeta::b: test\n")
                return 0
            kwargs["stdout"].write(
                f"test result: ok. 0 passed; 0 failed; {ignored} ignored; 0 measured; 0 filtered out\n".encode()
            )
            return 124

        class Snapshot:
            manifest = {"fixture": "owned"}

            def __init__(self, binary: Path, *, producer: dict) -> None:
                assert binary == Path("/producer/debug/aiperf")
                assert producer["producer_argv"][0:2] == ["cargo", "test"]
                assert producer["build_input_freshness"] is gates[0].token
                owners.append(self)

            def __enter__(self) -> Snapshot:
                order.append("snapshot-enter")
                return self

            def __exit__(self, *_args: object) -> None:
                order.append("snapshot-exit")

            def environment(self) -> dict[str, str]:
                return {"PINNED": "same-owner"}

        monkeypatch.setattr(lane, "run_command", command)
        monkeypatch.setattr(lane, "ExecutableSnapshot", Snapshot)
        monkeypatch.setattr(lane, "BuildInputGate", InputGate)
        monkeypatch.setattr(lane, "producer_provenance", provenance)

        args = argparse.Namespace(
            only="",
            results_dir=results_dir,
            profile="debug",
            features="",
            threads=1,
            timeout=30,
            batch=None,
        )
        assert lane.cmd_run(args) == 0
        assert len(owners) == len(gates) == 1 and len(calls) == 4
        assert order == [
            "gate-enter",
            "producer-verdict",
            "snapshot-enter",
            "snapshot-exit",
            "gate-exit",
        ]
        assert gates[0].aborted  # timeout/vacuity must not bless the target stamp
        assert "--no-run" in calls[0] and all("--test" in call for call in calls[1:])
        payload = json.loads((results_dir / "results.json").read_text(encoding="utf-8"))
        row = payload["alpha"]
        assert row["verdict"] == lane.VACUOUS
        assert "exceeded per-suite timeout" in row["note"]
        assert "executed 0 tests" in row["note"]
