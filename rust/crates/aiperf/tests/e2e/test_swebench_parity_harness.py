# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline manual-parity guard tests; no Harbor import, corpus or Docker effects."""

import copy
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from swebench_harbor_parity import (
    EVAL_RUN_INFRA_CAUSES,
    EVAL_RUN_RETRY_POLICY,
    RETRY_POLICY,
    ExactDockerEnvironment,
    raw_native_outcome,
    retry_policy,
    validate_native,
)


def inputs():
    pins = {
        "instances": [
            {"instance_id": f"synthetic-{i}", "ordinal": i} for i in range(50)
        ],
        "selection": {"ordinals": list(range(50)), "digest_sha256": "fixture"},
        "lock_digest": "fixture",
    }
    native = {
        "selection": pins["selection"],
        "dataset_lock_sha256": "fixture",
        "cases": [
            {
                "instance_id": row["instance_id"],
                "ordinal": row["ordinal"],
                "mode": mode,
                "evidence_directory": f"{row['ordinal']:08}-{mode}",
                "reward": {"reward": 0.0},
            }
            for row in pins["instances"]
            for mode in ["gold", "no-op"]
        ],
    }
    return native, pins


class ParityGuardTests(unittest.TestCase):
    def test_complete_unique_selection_is_admitted(self):
        native, pins = inputs()
        validate_native(native, pins)

    def test_duplicate_or_missing_cases_refuse(self):
        native, pins = inputs()
        native["cases"][-1] = copy.deepcopy(native["cases"][0])
        with self.assertRaises(ValueError):
            validate_native(native, pins)
        native, pins = inputs()
        native["cases"].pop()
        with self.assertRaises(ValueError):
            validate_native(native, pins)

    def test_wrong_lock_nonfinite_or_unsafe_identity_refuses(self):
        for field, value in [
            ("reward", {"reward": float("nan")}),
            ("instance_id", "../../escape"),
            ("evidence_directory", "../../escape"),
        ]:
            native, pins = inputs()
            native["cases"][0][field] = value
            with self.assertRaises(ValueError):
                validate_native(native, pins)
        native, pins = inputs()
        native["dataset_lock_sha256"] = "other"
        with self.assertRaises(ValueError):
            validate_native(native, pins)

    def test_refused_preexisting_names_are_never_cleaned(self):
        with tempfile.TemporaryDirectory() as root:
            env = ExactDockerEnvironment(
                Path(root),
                SimpleNamespace(
                    config=SimpleNamespace(verifier=SimpleNamespace(user=None))
                ),
                "linux",
                "fixture",
            )
            calls = []
            env.docker = lambda args, **kwargs: calls.append(args)
            env.cleanup()
            self.assertEqual(calls, [])
            receipt = json.loads((Path(root) / "cleanup.json").read_text())
            self.assertIsNone(receipt["container_id"])

    def test_shared_image_content_is_retained_by_removing_only_owned_tag(self):
        with tempfile.TemporaryDirectory() as root:
            env = ExactDockerEnvironment(
                Path(root),
                SimpleNamespace(
                    config=SimpleNamespace(verifier=SimpleNamespace(user=None))
                ),
                "linux",
                "fixture",
            )
            env.image_id = "sha256:" + "a" * 64
            env.preexisting_ids = {env.image_id}
            calls = []

            def docker(args, **kwargs):
                calls.append(args)
                if args[1] == "inspect":
                    return SimpleNamespace(returncode=1, stderr=b"No such image")
                return SimpleNamespace(returncode=0)

            env.docker = docker
            env.cleanup()
            self.assertEqual(
                calls,
                [["image", "rm", env.image_tag], ["image", "inspect", env.image_tag]],
            )
            self.assertTrue(
                json.loads((Path(root) / "cleanup.json").read_text())[
                    "preexisting_image_retained"
                ]
            )

    def test_infra_incomplete_exclusion_admitted(self):
        native, pins = inputs()
        excluded = {
            "instance_id": "synthetic-0",
            "ordinal": 0,
            "mode": "gold",
            "patch_sha256": "sha256:" + "0" * 64,
            "infra_incomplete": "reward-archive-readback",
            "trials": 2,
            "evidence_directory": "00000000-gold",
        }
        native["cases"][0] = excluded
        validate_native(native, pins)

    def test_capture_fence_mid_run_class_admitted(self):
        # The mid-run fence class is admitted alongside 'reward-archive-readback'
        # so both the published evidence and new runs validate.
        native, pins = inputs()
        excluded = {
            "instance_id": "synthetic-0",
            "ordinal": 0,
            "mode": "gold",
            "patch_sha256": "sha256:" + "0" * 64,
            "infra_incomplete": "capture-fence-mid-run",
            "trials": 2,
            "evidence_directory": "00000000-gold",
        }
        native["cases"][0] = excluded
        validate_native(native, pins)

    def test_capture_fence_cleanup_uncertain_class_admitted(self):
        # The completed-verifier, fence-tainted-cleanup class is admitted
        # alongside the other two classes.
        native, pins = inputs()
        excluded = {
            "instance_id": "synthetic-0",
            "ordinal": 0,
            "mode": "gold",
            "patch_sha256": "sha256:" + "0" * 64,
            "infra_incomplete": "capture-fence-cleanup-uncertain",
            "trials": 2,
            "evidence_directory": "00000000-gold",
        }
        native["cases"][0] = excluded
        validate_native(native, pins)

    def test_unknown_exclusion_class_refuses(self):
        native, pins = inputs()
        native["cases"][0] = {
            "instance_id": "synthetic-0",
            "ordinal": 0,
            "mode": "gold",
            "patch_sha256": "sha256:" + "0" * 64,
            "infra_incomplete": "unknown-transient",
            "trials": 2,
            "evidence_directory": "00000000-gold",
        }
        with self.assertRaises(ValueError):
            validate_native(native, pins)

    def test_excluded_row_must_not_carry_completed_outcome(self):
        native, pins = inputs()
        native["cases"][0] = {
            "instance_id": "synthetic-0",
            "ordinal": 0,
            "mode": "gold",
            "patch_sha256": "sha256:" + "0" * 64,
            "infra_incomplete": "reward-archive-readback",
            "trials": 2,
            "reward": {"reward": 0.0},
            "evidence_directory": "00000000-gold",
        }
        with self.assertRaises(ValueError):
            validate_native(native, pins)

    def test_excluded_row_requires_two_attempts(self):
        native, pins = inputs()
        native["cases"][0] = {
            "instance_id": "synthetic-0",
            "ordinal": 0,
            "mode": "gold",
            "patch_sha256": "sha256:" + "0" * 64,
            "infra_incomplete": "reward-archive-readback",
            "trials": 1,
            "evidence_directory": "00000000-gold",
        }
        with self.assertRaises(ValueError):
            validate_native(native, pins)

    def test_eval_run_route_admits_only_typed_infrastructure_causes(self):
        stop = (
            Path(__file__).resolve().parents[4] / "crates/core/src/model/agent/stop.rs"
        )
        blocks = re.findall(
            r"strict_unit_enum!\(\s*InfrastructureCause\s*,(.*?)\);",
            stop.read_text(encoding="utf-8"),
            flags=re.DOTALL,
        )
        self.assertEqual(
            len(blocks), 1, "InfrastructureCause wire block must exist uniquely"
        )
        rust_causes = re.findall(
            r'"([^"\n]+)"\s*=>\s*InfrastructureCause::[A-Za-z_][A-Za-z_0-9]*',
            blocks[0],
        )
        self.assertTrue(
            rust_causes, "InfrastructureCause wire tokens must not be empty"
        )
        self.assertEqual(
            len(rust_causes), len(set(rust_causes)), "duplicate Rust wire tokens"
        )
        self.assertEqual(EVAL_RUN_INFRA_CAUSES, set(rust_causes))
        causes = {
            "environment_open",
            "container_lost",
            "freeze_failed",
            "trajectory_storage",
        }
        self.assertEqual(EVAL_RUN_INFRA_CAUSES, causes)
        for cause in sorted(causes):
            native, pins = inputs()
            native["route"] = "eval_run"
            native["cases"][0] = {
                "instance_id": "synthetic-0",
                "ordinal": 0,
                "mode": "gold",
                "patch_sha256": "sha256:" + "0" * 64,
                "infra_incomplete": cause,
                "trials": 2,
                "evidence_directory": "00000000-gold",
            }
            validate_native(native, pins)
        # The flat route's capture-fence classes cannot occur on eval run, and
        # eval run's causes are not flat-route classes.
        for route, cause in [
            ("eval_run", "capture-fence-mid-run"),
            ("eval_run", "reward-archive-readback"),
            ("flat", "container_lost"),
        ]:
            native, pins = inputs()
            native["route"] = route
            native["cases"][0] = {
                "instance_id": "synthetic-0",
                "ordinal": 0,
                "mode": "gold",
                "patch_sha256": "sha256:" + "0" * 64,
                "infra_incomplete": cause,
                "trials": 2,
                "evidence_directory": "00000000-gold",
            }
            with self.assertRaises(ValueError, msg=f"{route}/{cause}"):
                validate_native(native, pins)

    def test_unknown_route_refuses_and_absent_route_is_flat(self):
        native, pins = inputs()
        native["route"] = "sidecar"
        with self.assertRaises(ValueError):
            validate_native(native, pins)
        self.assertEqual(retry_policy("flat"), RETRY_POLICY)
        self.assertEqual(retry_policy("eval_run"), EVAL_RUN_RETRY_POLICY)

    def test_eval_run_raw_outcome_reads_the_suite_artifacts(self):
        with tempfile.TemporaryDirectory() as root:
            native_root = Path(root)
            row = {
                "instance_id": "synthetic-0",
                "evidence_directory": "00000000-gold",
            }
            trial = native_root / "00000000-gold/run/trials/native/synthetic-0/rep-0"
            for index, image in [(0, "sha256:" + "a" * 64), (1, "sha256:" + "b" * 64)]:
                trial_dir = trial / f"trial-{index}"
                trial_dir.mkdir(parents=True)
                (trial_dir / "trial.json").write_text(json.dumps({"image_id": image}))
            results = native_root / "00000000-gold/run/results.jsonl"
            scored = {
                "task_id": "synthetic-0",
                "status": "finished",
                "classification": {"kind": "scored"},
                "reward": 1.0,
            }
            results.write_text(json.dumps(scored) + "\n")
            # The final attempt's image, the trial row's reward.
            self.assertEqual(
                raw_native_outcome(native_root, row, "eval_run"),
                ({"reward": 1.0}, {"image_id": "sha256:" + "b" * 64}),
            )
            for broken in [
                scored | {"task_id": "synthetic-1"},
                scored | {"classification": {"kind": "infrastructure_failed"}},
            ]:
                results.write_text(json.dumps(broken) + "\n")
                with self.assertRaises(ValueError):
                    raw_native_outcome(native_root, row, "eval_run")
            results.write_text(json.dumps(scored) + "\n")
            (trial / "trial-0" / "trial.json").unlink()
            (trial / "trial-0").rmdir()
            with self.assertRaises(ValueError, msg="attempt ordinals must be dense"):
                raw_native_outcome(native_root, row, "eval_run")
            # Like the Rust side, an unexpected trial entry is refused, never skipped.
            (trial / "trial-0").mkdir()
            (trial / "trial-0" / "trial.json").write_text(
                json.dumps({"image_id": "sha256:" + "a" * 64})
            )
            self.assertEqual(
                raw_native_outcome(native_root, row, "eval_run")[0], {"reward": 1.0}
            )
            (trial / "stray").mkdir()
            with self.assertRaises(ValueError, msg="unexpected trial entry"):
                raw_native_outcome(native_root, row, "eval_run")

    def test_flat_raw_outcome_reads_the_cli_stdout(self):
        with tempfile.TemporaryDirectory() as root:
            native_root = Path(root)
            case = native_root / "00000000-gold"
            case.mkdir()
            (case / "native.stdout.json").write_text(
                json.dumps(
                    {"reward": {"reward": 0.0}, "image_evidence": {"image_id": "x"}}
                )
            )
            self.assertEqual(
                raw_native_outcome(
                    native_root, {"evidence_directory": "00000000-gold"}, "flat"
                ),
                ({"reward": 0.0}, {"image_id": "x"}),
            )


if __name__ == "__main__":
    unittest.main()
