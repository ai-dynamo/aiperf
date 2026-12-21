# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source-only fixture ownership checks, not native Rust execution evidence."""

import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "crates/workloads"
REPLAY = "crates/workloads/tests/fixtures/recorded_agent_replay"
LOCAL_SUITES = (
    "recorded_agent_atif_import",
    "recorded_agent_claude_import",
    "recorded_agent_codex_import",
    "recorded_agent_session_discovery",
    "recorded_agent_session_lowering",
)
PINCH_TASKS = (
    "task_k8s_debugging",
    "task_skill_search",
)


def workspace_assets(source: str) -> list[Path]:
    """Resolve the deliberately closed workspace-root literal-join grammar."""
    paths = re.findall(
        r'aiperf_test_support::workspace_root\(\)\s*\.join\(\s*"([^"\n]+)"\s*,?\s*\)',
        source,
    )
    assert paths, "expected existing dev-only workspace_root API"
    for relative in paths:
        assert not Path(relative).is_absolute() and ".." not in Path(relative).parts
        assert (ROOT / relative).exists(), (
            f"missing committed fixture owner: {relative}"
        )
    return [ROOT / relative for relative in paths]


MANIFEST_JOIN = re.compile(
    r'env!\("CARGO_MANIFEST_DIR"\)\s*\)?\s*\.join\(\s*"([^"\n]+)"\s*,?\s*\)'
)
MANIFEST_HELPER_LEAF = re.compile(r'\bfixture\(\s*"([^"\n]+)"')
MANIFEST_CONCAT = re.compile(
    r'concat!\(\s*env!\("CARGO_MANIFEST_DIR"\)\s*,\s*"(/[^"\n]+)"\s*,?\s*\)'
)


def crate_root(path: Path) -> Path:
    """The nearest ancestor owning a Cargo.toml, i.e. the file's crate root."""
    for candidate in path.parents:
        if (candidate / "Cargo.toml").is_file():
            return candidate
    raise AssertionError(f"no Cargo.toml owner for {path}")


def manifest_relative_fixture_assets(source: str, crate: Path) -> list[Path]:
    """Resolve every CARGO_MANIFEST_DIR-relative fixture literal in a source.

    The `workspace_root()` grammar above cannot see the manifest-relative shape
    the product suites actually use, so a consumer that names a fixture through
    an owner that does not hold it goes unnoticed. This grammar covers the
    direct `.join("...")`, `fixture("...")`, and compile-time `concat!` forms.

    Only literals naming a `fixtures` path segment are treated as fixture
    paths: helper-relative leaves (`fixture("atif/...")` inside the input crate)
    carry no owner segment and are checked by the local-helper tests instead.
    """
    literals = (
        MANIFEST_JOIN.findall(source)
        + MANIFEST_HELPER_LEAF.findall(source)
        + [suffix.lstrip("/") for suffix in MANIFEST_CONCAT.findall(source)]
    )
    resolved = []
    for relative in literals:
        if "fixtures" not in Path(relative).parts:
            continue
        target = (crate / relative).resolve()
        assert target.exists(), (
            "manifest-relative fixture path does not resolve: "
            f"{crate.name} -> {relative}"
        )
        resolved.append(target)
    return resolved


class EngineInputFixtureRoots(unittest.TestCase):
    def test_graph_input_cross_owner_sources_use_existing_dev_root(self) -> None:
        source = (INPUT / "src/input/graph_input/tests.rs").read_text()
        self.assertEqual(
            workspace_assets(source),
            [
                ROOT / REPLAY,
                ROOT
                / REPLAY
                / "recordings/pinchbench-openclaw-task_k8s_debugging-recording.json.zst",
            ],
        )
        self.assertTrue((ROOT / REPLAY / "canonical_manifest.json").is_file())

    def test_pinch_recordings_keep_their_recorded_agent_owner(self) -> None:
        source = (
            INPUT / "tests/input/integration/recorded_agent_pinch_fixture.rs"
        ).read_text()
        self.assertEqual(workspace_assets(source), [ROOT / REPLAY / "recordings"])
        for task in PINCH_TASKS:
            self.assertTrue(
                (
                    ROOT
                    / REPLAY
                    / f"recordings/pinchbench-openclaw-{task}-recording.json.zst"
                ).is_file()
            )
        local = (
            INPUT / "tests/input/fixtures/recorded_agent_replay/benchmark/pinchbench"
        )
        self.assertTrue((local / "source-provenance.json").is_file())

    def test_manifest_local_helpers_are_not_rewritten_for_scanner_overtaint(
        self,
    ) -> None:
        for suite in LOCAL_SUITES:
            with self.subTest(suite=suite):
                source = (INPUT / f"tests/input/integration/{suite}.rs").read_text()
                prefix = re.search(
                    r'Path::new\(env!\("CARGO_MANIFEST_DIR"\)\)\s*'
                    r'\.join\("(tests/input/fixtures/[^"\n]+)"\)',
                    source,
                )
                assert prefix is not None
                for leaf in re.findall(r'\bfixture\(\s*"([^"\n]*)"', source):
                    target = INPUT / prefix[1] / leaf
                    self.assertNotIn("..", target.relative_to(INPUT).parts)
                    self.assertTrue(target.exists(), str(target))
        source = (
            INPUT / "tests/input/integration/recorded_agent_pinch_fixture.rs"
        ).read_text()
        self.assertIn(
            'Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/input/fixtures/recorded_agent_replay")',
            source,
        )

    def test_dynamic_local_fixture_names_resolve_inside_the_input_owner(self) -> None:
        sources = {
            name: (
                INPUT / f"tests/input/integration/recorded_agent_{name}_import.rs"
            ).read_text()
            for name in ("atif", "claude")
        }
        cases = (
            (
                "atif",
                "atif_directory_discovery_enumerates_trial_trajectory_members",
                "atif",
                False,
            ),
            (
                "claude",
                "subagent_sessions_reject_ambiguous_or_invalid_parent_links",
                "adversarial/claude_code/subagents",
                True,
            ),
            (
                "claude",
                "main_adversarial_fixtures_keep_private_values_out_of_diagnostics",
                "adversarial/claude_code",
                True,
            ),
        )
        base = INPUT / "tests/input/fixtures/recorded_agent_session_import"
        for dialect, function, directory, first in cases:
            body = (
                sources[dialect].split(f"fn {function}()", 1)[1].split("#[test]", 1)[0]
            )
            table = body.split(" in [", 1)[1].split("] {", 1)[0]
            names = re.findall(
                r'\(\s*"([^"\n]+)"' if first else r'\(\s*"[^"\n]+",\s*"([^"\n]+)"',
                table,
            )
            self.assertTrue(names)
            for name in names:
                target = (base / directory / name).resolve()
                self.assertTrue(target.is_relative_to(INPUT))
                self.assertTrue(target.exists(), str(target))
                if directory.endswith("subagents"):
                    leaves = ["main.jsonl"]
                    if name == "duplicate_final_session":
                        leaves.append("other.jsonl")
                    else:
                        leaves.append("main/subagents/agent-aaa.jsonl")
                        if name == "duplicate_subagent":
                            leaves.append("main/subagents/agent-bbb.jsonl")
                        if name == "multiple_main_matches":
                            leaves.append("other.jsonl")
                    for leaf in leaves:
                        self.assertTrue((target / leaf).is_file(), str(target / leaf))

    def test_a_parent_path_outside_the_root_api_is_rejected(self) -> None:
        source = (
            "let root = aiperf_test_support::workspace_root()"
            '.join("../../missing-owner/tests/fixtures/recorded_agent_replay");'
        )
        with self.assertRaises(AssertionError):
            workspace_assets(source)
        manifest_join = (
            'Path::new(env!("CARGO_MANIFEST_DIR")).join("../../missing-owner");'
        )
        with self.assertRaisesRegex(AssertionError, "workspace_root API"):
            workspace_assets(manifest_join)

    def test_a_wrong_fixture_owner_is_rejected_with_the_root_api(self) -> None:
        wrong_owner = (
            "aiperf_test_support::workspace_root().join("
            '"crates/engine/tests/runtime/fixtures/recorded_agent_session_import/atif/v1.8-tools.json")'
        )
        with self.assertRaisesRegex(AssertionError, "missing committed fixture owner"):
            workspace_assets(wrong_owner)
        corrected = wrong_owner.replace(
            "crates/engine/tests/runtime/fixtures/",
            "crates/workloads/tests/input/fixtures/",
        )
        self.assertEqual(len(workspace_assets(corrected)), 1)

    def test_manifest_relative_fixture_joins_resolve_across_the_workspace(
        self,
    ) -> None:
        """No consumer may keep a manifest-relative path to a fixture owner
        that does not hold the fixture."""
        consumers = [
            path
            for path in sorted(ROOT.glob("crates/**/*.rs"))
            if 'env!("CARGO_MANIFEST_DIR")' in path.read_text(errors="replace")
        ]
        self.assertTrue(consumers, "expected manifest-relative consumers")
        resolved = [
            target
            for path in consumers
            for target in manifest_relative_fixture_assets(
                path.read_text(errors="replace"), crate_root(path)
            )
        ]
        self.assertTrue(resolved, "expected manifest-relative fixture paths")
        # The recorded-agent session-import tree lives in the input crate;
        # every consumer of it must resolve inside that crate.
        session_import = [
            t for t in resolved if "recorded_agent_session_import" in t.parts
        ]
        self.assertTrue(session_import)
        for target in session_import:
            self.assertTrue(target.is_relative_to(INPUT / "tests/input/fixtures"))

    def test_a_wrong_fixture_owner_is_rejected_in_manifest_relative_form(self) -> None:
        crate = ROOT / "crates/aiperf"
        wrong_owner = (
            'Path::new(env!("CARGO_MANIFEST_DIR")).join('
            '"../workloads/tests/fixtures/recorded_agent_session_import")'
        )
        with self.assertRaisesRegex(AssertionError, "does not resolve"):
            manifest_relative_fixture_assets(wrong_owner, crate)
        corrected = wrong_owner.replace(
            "../workloads/tests/fixtures/", "../workloads/tests/input/fixtures/"
        )
        self.assertEqual(
            manifest_relative_fixture_assets(corrected, crate),
            [
                ROOT
                / "crates/workloads/tests/input/fixtures/recorded_agent_session_import"
            ],
        )
        # The helper-argument form the CLI graph suite uses is covered too.
        helper = 'fixture("../engine/tests/runtime/fixtures/graph_inspection/aiperf-trace.json")'
        with self.assertRaisesRegex(AssertionError, "does not resolve"):
            manifest_relative_fixture_assets(helper, crate)
        # Runtime concat paths need checking as well as compile-time includes.
        wrong_concat = (
            'concat!(env!("CARGO_MANIFEST_DIR"), '
            '"/../../../tests/fixtures/dag/agentperf_v2_loop.dag.jsonl")'
        )
        with self.assertRaisesRegex(AssertionError, "does not resolve"):
            manifest_relative_fixture_assets(wrong_concat, crate)
        valid_concat = wrong_concat.replace("/../../../tests/", "/../../tests/")
        self.assertEqual(
            manifest_relative_fixture_assets(valid_concat, crate),
            [ROOT / "tests/fixtures/dag/agentperf_v2_loop.dag.jsonl"],
        )

    def test_fixture_support_is_only_a_dev_dependency(self) -> None:
        manifest = tomllib.loads((INPUT / "Cargo.toml").read_text())
        self.assertIn("aiperf-test-support", manifest["dev-dependencies"])
        for table in ("dependencies", "build-dependencies"):
            self.assertNotIn("aiperf-test-support", manifest.get(table, {}))


if __name__ == "__main__":
    unittest.main()
