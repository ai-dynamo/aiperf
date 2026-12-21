# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stdlib sampler checks. Run only on AWS: python3 -I PATH/test_measure_tree.py."""

import contextlib
import importlib.util
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).with_name("measure_tree.py")
SPEC = importlib.util.spec_from_file_location("weka_measure_tree", SCRIPT)
SAMPLER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SAMPLER)


class SamplerTests(unittest.TestCase):
    def test_stat_comm_with_spaces_and_parentheses(self):
        rest = ["S", "42"] + ["0"] * 17 + ["9876"]
        with mock.patch.object(
            Path, "read_text", return_value="123 (x ) y) " + " ".join(rest)
        ):
            self.assertEqual(SAMPLER.identity(123), (42, 9876))

    def test_pid_reuse_and_missing_pss_are_not_zero(self):
        for raced in (True, False):
            with (
                self.subTest(raced=raced),
                mock.patch.object(Path, "iterdir", return_value=[Path("/proc/123")]),
                mock.patch.object(
                    SAMPLER,
                    "identity",
                    side_effect=[(1, 7), (1, 8), (1, 8)] if raced else None,
                    return_value=(1, 7),
                ),
                mock.patch.object(SAMPLER, "fields", return_value=None),
            ):
                sample = SAMPLER.snapshot(123)
                self.assertFalse(sample["complete"])
                self.assertIsNone(sample["tree_pss_kib"])

    def test_ppid_only_change_rejects_reparented_process(self):
        with (
            mock.patch.object(Path, "iterdir", return_value=[Path("/proc/123")]),
            mock.patch.object(
                SAMPLER,
                "identity",
                side_effect=[(1, 7), (2, 7), (2, 7)],
            ),
            mock.patch.object(SAMPLER, "fields", return_value={"Pss": 11}) as fields,
        ):
            sample = SAMPLER.snapshot(123)
        fields.assert_not_called()
        self.assertFalse(sample["complete"])
        self.assertFalse(sample["processes"][0]["identity_stable"])
        self.assertIsNone(sample["tree_pss_kib"])

    def test_identity_change_after_smaps_discards_read_bytes(self):
        with (
            mock.patch.object(Path, "iterdir", return_value=[Path("/proc/123")]),
            mock.patch.object(
                SAMPLER,
                "identity",
                side_effect=[(1, 7), (1, 7), (1, 8), (1, 8)],
            ),
            mock.patch.object(SAMPLER, "fields", return_value={"Pss": 11}) as fields,
        ):
            sample = SAMPLER.snapshot(123)
        self.assertEqual(fields.call_count, 2)
        self.assertEqual(
            fields.call_args_list[0].args[0], Path("/proc/123/smaps_rollup")
        )
        self.assertFalse(sample["complete"])
        self.assertIsNone(sample["processes"][0]["smaps_kib"])
        self.assertIsNone(sample["tree_pss_kib"])

    def test_ancestor_final_revalidation_invalidates_whole_tree(self):
        identities = {
            123: iter([(1, 7), (1, 7), (1, 7), (2, 7)]),
            124: iter([(123, 8), (123, 8), (123, 8), (123, 8)]),
        }
        with (
            mock.patch.object(
                Path, "iterdir", return_value=[Path("/proc/123"), Path("/proc/124")]
            ),
            mock.patch.object(
                SAMPLER, "identity", side_effect=lambda pid: next(identities[pid])
            ),
            mock.patch.object(SAMPLER, "fields", return_value={"Pss": 11}),
        ):
            sample = SAMPLER.snapshot(123)
        # Both rows passed their own before/after reads. Only the final ancestor
        # check observes reparenting, and must invalidate the aggregate.
        self.assertTrue(all(row["identity_stable"] for row in sample["processes"]))
        self.assertTrue(
            all(row["smaps_kib"] == {"Pss": 11} for row in sample["processes"])
        )
        self.assertFalse(sample["complete"])
        self.assertIsNone(sample["tree_pss_kib"])

    def test_stable_tree_pss_sums_once(self):
        with (
            mock.patch.object(
                Path, "iterdir", return_value=[Path("/proc/123"), Path("/proc/124")]
            ),
            mock.patch.object(
                SAMPLER,
                "identity",
                side_effect=lambda pid: (1, 7) if pid == 123 else (123, 8),
            ),
            mock.patch.object(SAMPLER, "fields", return_value={"Pss": 11}),
        ):
            sample = SAMPLER.snapshot(123)
            self.assertTrue(sample["complete"])
            self.assertEqual(sample["tree_pss_kib"], 22)

    def test_subprocess_exit_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as directory:
            for code in (0, 7):
                prefix = Path(directory) / f"exit-{code}"
                command = [
                    sys.executable,
                    "-I",
                    str(SCRIPT),
                    str(prefix),
                    "--",
                    sys.executable,
                    "-I",
                    "-c",
                    f"raise SystemExit({code})",
                ]
                result = subprocess.run(
                    command, capture_output=True, text=True, timeout=15, check=False
                )
                self.assertEqual(result.returncode, code, result.stderr)
                summary = json.loads(result.stdout)
                self.assertEqual(summary["exit_code"], code)
                self.assertIsNone(summary["sampler_error"])
                original = Path(f"{prefix}.pss.jsonl").read_bytes()
                repeated = subprocess.run(
                    command, capture_output=True, timeout=15, check=False
                )
                self.assertNotEqual(repeated.returncode, 0)
                self.assertEqual(original, Path(f"{prefix}.pss.jsonl").read_bytes())

    def test_snapshot_failure_preserves_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "failure"
            argv = [
                str(SCRIPT),
                str(prefix),
                "--",
                sys.executable,
                "-I",
                "-c",
                "import time; time.sleep(60)",
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(
                    SAMPLER, "snapshot", side_effect=OSError("injected proc failure")
                ),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(SAMPLER.main(), 1)
            self.assertIn(
                "injected proc failure", json.loads(output.getvalue())["sampler_error"]
            )
            self.assertIn('"summary"', Path(f"{prefix}.pss.jsonl").read_text())

    def test_interrupt_kills_term_ignoring_descendant(self):
        self.check_term_ignoring_descendant_cleanup(interrupt=True)

    def test_normal_root_exit_kills_term_ignoring_descendant(self):
        self.check_term_ignoring_descendant_cleanup(interrupt=False)

    def check_term_ignoring_descendant_cleanup(self, *, interrupt):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "interrupt"
            ready = Path(directory) / "ready"
            release = Path(directory) / "release"
            worker = Path(directory) / "worker.py"
            worker.write_text(
                "import os, signal, sys, time\n"
                "from pathlib import Path\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "pid = os.fork()\n"
                "if pid == 0:\n"
                "    while True: time.sleep(1)\n"
                "ready = Path(sys.argv[1])\n"
                "temporary = ready.with_suffix('.tmp')\n"
                "temporary.write_text(str(pid))\n"
                "temporary.replace(ready)\n"
                "while not Path(sys.argv[2]).exists(): time.sleep(0.01)\n"
            )
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    str(SCRIPT),
                    str(prefix),
                    "--",
                    sys.executable,
                    "-I",
                    str(worker),
                    str(ready),
                    str(release),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            descendant = None
            descendant_fd = None
            try:
                deadline = time.monotonic() + 10
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(ready.exists(), "worker readiness timeout")
                descendant = int(ready.read_text())
                descendant_fd = os.pidfd_open(descendant)
                if interrupt:
                    process.send_signal(signal.SIGTERM)
                else:
                    release.touch()
                stdout, stderr = process.communicate(timeout=10)
                summary = json.loads(stdout)
                if interrupt:
                    self.assertNotEqual(process.returncode, 0, stderr)
                    self.assertIn("InterruptedError", summary["sampler_error"])
                else:
                    self.assertEqual(process.returncode, 0, stderr)
                    self.assertEqual(summary["exit_code"], 0)
                    self.assertIsNone(summary["sampler_error"])
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    try:
                        text = Path(f"/proc/{descendant}/stat").read_text()
                    except FileNotFoundError:
                        break
                    if text[text.rindex(")") + 2 :].split()[0] == "Z":
                        break
                    time.sleep(0.01)
                else:
                    self.fail("descendant remains running after sampler cleanup")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate(timeout=5)
                if descendant_fd is not None:
                    # A pidfd cannot target a process that reused this numeric PID.
                    try:
                        signal.pidfd_send_signal(descendant_fd, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    finally:
                        os.close(descendant_fd)


if __name__ == "__main__":
    unittest.main()
