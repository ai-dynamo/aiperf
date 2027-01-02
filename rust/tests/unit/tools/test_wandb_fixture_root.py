# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source-only W&B SDK locator guards; never import or execute the optional SDK.

These checks cover the authored locator and fixture identity, not Rust execution
or SDK availability. Keep this file runnable with stdlib unittest independently
of the application pytest/conftest environment.
"""

import hashlib
import json
import re
import tomllib
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_OWNER = _ROOT / "crates/results"
# The W&B sink is the `export::wandb` module of `aiperf-results`; the short
# names below map onto its module paths.
_MODULE_PATHS = {
    "src/lib.rs": "src/export/wandb.rs",
    "src/online.rs": "src/export/wandb/online.rs",
    "src/tests.rs": "src/export/wandb/tests.rs",
    "src/online_tests.rs": "src/export/wandb/online_tests.rs",
}


def _locator() -> str:
    source = (_OWNER / _MODULE_PATHS["src/tests.rs"]).read_text()
    return source.split("fn wandb_python() -> Option<PathBuf> {", 1)[1].split(
        "\n}\n", 1
    )[0]


class WandbFixtureRootTests(unittest.TestCase):
    def test_default_interpreter_uses_workspace_owner_not_manifest_depth(self) -> None:
        locator = _locator()
        self.assertRegex(
            locator,
            r"let candidate = aiperf_test_support::workspace_root\(\)"
            r'\s*\.join\("\.venv/bin/python"\);',
        )
        self.assertNotIn("CARGO_MANIFEST_DIR", locator)
        self.assertNotIn("../", locator)

    def test_explicit_override_and_optional_default_keep_existing_guards(self) -> None:
        locator = _locator()
        override, default = locator.split("    let candidate =", 1)
        # The explicit override reads through the environment owner, and keeps
        # the invalid-Unicode-as-absent semantics the raw `std::env::var` read
        # had, so a corrupt value still reaches the default probe.
        self.assertRegex(
            override,
            r"if let Some\(p\) = aiperf_core::env::read_raw\(AIPERF_WANDB_PYTHON_ENV\)"
            r"\s*\.ok\(\)\s*\.flatten\(\)\s*\{",
        )
        self.assertNotIn("std::env::var", override)
        self.assertIn("let p = PathBuf::from(p);", override)
        self.assertIn("p.exists() && wandb_imports_at(&p)", override)
        self.assertIn("AIPERF_WANDB_PYTHON is set but is not a wandb-bearing", override)
        self.assertIn("assert_locked_sdk(&p);\n        return Some(p);", override)
        self.assertIn(
            "if candidate.exists() && wandb_imports_at(&candidate) {\n"
            "        assert_locked_sdk(&candidate);\n"
            "        return Some(candidate);\n    }",
            default,
        )
        self.assertIn("LOUD SKIP: no wandb-bearing python", default)
        self.assertTrue(default.rstrip().endswith("None"))

    def test_shared_root_dependency_is_dev_only(self) -> None:
        manifest = tomllib.loads((_OWNER / "Cargo.toml").read_text())
        # The merged crate's dev entry unions its modules' features
        # (`tracing` for the telemetry suites); it stays a dev-only edge.
        self.assertTrue(
            manifest["dev-dependencies"].get("aiperf-test-support")["workspace"]
        )
        for section in ("dependencies", "build-dependencies"):
            self.assertNotIn("aiperf-test-support", manifest.get(section, {}))
        workspace = tomllib.loads((_ROOT / "Cargo.toml").read_text())
        edge = workspace["workspace"]["dependencies"]["aiperf-test-support"]
        root_owner = _ROOT / edge["path"]
        self.assertEqual(
            tomllib.loads((root_owner / "Cargo.toml").read_text())["package"]["name"],
            "aiperf-test-support",
        )
        self.assertRegex(
            (root_owner / "src/lib.rs").read_text(),
            r"pub fn workspace_root\(\) -> PathBuf",
        )

    def test_package_local_golden_identity_and_artifact_inventory(self) -> None:
        golden = _OWNER / "tests/export_wandb/golden/wandb_oracle.json"
        payload = golden.read_bytes()
        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            "08bbdfa56de501942a82084bae3de5743258216ba20d71d7aef9198ddbb0bdf1",
        )
        data = json.loads(payload)
        self.assertEqual(data["schema"], "aiperf.wandb-oracle/1")
        self.assertEqual(
            data["artifact_names"],
            [
                "link.json",
                "out.csv",
                "run_timeslices.csv",
                "data.jsonl",
                "m.parquet",
                "plots/latency.html",
            ],
        )
        for relative, expected_reads in (
            ("src/tests.rs", 2),
            ("src/online_tests.rs", 1),
        ):
            source = (_OWNER / _MODULE_PATHS[relative]).read_text()
            self.assertEqual(
                len(
                    re.findall(
                        r'\.join\("tests/export_wandb/golden/wandb_oracle\.json"\)',
                        source,
                    )
                ),
                expected_reads,
            )


if __name__ == "__main__":
    unittest.main()
