# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-only controls for transport test fixture ownership (no native build)."""

import hashlib
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path, PurePosixPath

from tools.repo_layout import NATIVE_ROOT, REPO_ROOT, to_repo_path

ROOT = NATIVE_ROOT
TRANSPORTS = ROOT / "crates/engine"
SOURCES = (
    "src/transports/grpc/sink/tests.rs",
    "src/transports/http/sink/agentx_error_component_capture.rs",
    "src/transports/http/sink/endpoint_dispatch/tests.rs",
)
TAIL = "crates/core/tests/endpoints/fixtures/chat_usage_trailer_live_tail.ndjson"
TAIL_SHA256 = "d2347078322c5e03a2f0b6aabdb625da22e2f40d2e62bfec5773c1b9f317c826"
# Relative `include!`/`include_str!`/`include_bytes!` literals resolve against the
# directory of the file that carries the invocation, so moving a test module into
# its own `tests.rs` silently invalidates every relative literal it held.
INCLUDE = re.compile(r'include(?:_str|_bytes)?!\s*\(\s*"([^"\n]+)"\s*\)')


def relative_includes(crate: Path):
    """Every relative include literal in the crate, with its resolved target."""
    found = []
    for source in sorted(crate.rglob("*.rs")):
        for match in INCLUDE.finditer(source.read_text()):
            literal = match.group(1)
            if literal.startswith("/") or re.match(r"^[A-Za-z]:", literal):
                continue
            found.append((source, literal, (source.parent / literal).resolve()))
    return found


def checked_tail(root: Path, relative: str) -> bytes:
    """Require the canonical owner, an existing leaf, and captured fixture bytes."""
    if ".." in PurePosixPath(relative).parts or relative != TAIL:
        raise ValueError("fixture must name the canonical endpoint owner")
    data = (root / relative).read_bytes()
    check_tail_bytes(data)
    return data


def check_tail_bytes(data: bytes) -> None:
    """Keep byte drift distinct from path existence or JSON parse success."""
    if len(data) != 1412 or hashlib.sha256(data).hexdigest() != TAIL_SHA256:
        raise ValueError("live tail bytes changed")


class TransportFixtureRootsTests(unittest.TestCase):
    def test_live_tail_uses_shared_root_without_manifest_parent(self):
        source = (TRANSPORTS / SOURCES[2]).read_text()
        helper = source.split("fn live_usage_trailer_tail() -> Vec<Value> {", 1)[1]
        helper = helper.split("\n}", 1)[0]
        self.assertIn("aiperf_test_support::workspace_root()", helper)
        self.assertIn(f'"{TAIL}"', helper)
        self.assertIn("std::fs::read_to_string(", helper)
        self.assertNotIn("CARGO_MANIFEST_DIR", helper)
        self.assertNotIn("include_str!", helper)
        self.assertRegex(
            helper,
            r"\.lines\(\)\s*\.map\(\|frame\| serde_json::from_str\(frame\)\.unwrap\(\)\)\s*\.collect\(\)",
        )

    def test_canonical_tail_keeps_captured_bytes_and_all_four_json_frames(self):
        data = checked_tail(ROOT, TAIL)
        frames = [json.loads(line) for line in data.decode().splitlines()]
        self.assertEqual(len(frames), 4)
        self.assertEqual(
            [
                frames[i]["choices"][0]["delta"]["tool_calls"][0]["index"]
                for i in (0, 1)
            ],
            [0, 1],
        )
        self.assertEqual(frames[2]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(frames[3]["choices"][0]["index"], 0)
        self.assertEqual(frames[3]["usage"]["total_tokens"], 1036)

    def test_fixture_checks_reject_parent_wrong_owner_missing_leaf_and_byte_drift(self):
        for relative in (
            "crates/inference/endpoints/tests/fixtures/chat_usage_trailer_live_tail.ndjson",
            "crates/workloads/tests/graph/fixtures/chat_usage_trailer_live_tail.ndjson",
        ):
            with self.subTest(relative=relative), self.assertRaises(ValueError):
                checked_tail(ROOT, relative)
        with self.assertRaises(FileNotFoundError):
            checked_tail(ROOT / "missing-transport-fixture-control", TAIL)
        with self.assertRaises(ValueError):
            check_tail_bytes(checked_tail(ROOT, TAIL) + b"\n")

    def test_hashed_fixture_checkout_is_blob_exact_with_autocrlf(self):
        """Exercise Git conversion, rather than normalizing captured bytes in tests."""
        fixtures = {
            TAIL: TAIL_SHA256,
            "crates/results/tests/export_wandb/golden/wandb_oracle.json": "08bbdfa56de501942a82084bae3de5743258216ba20d71d7aef9198ddbb0bdf1",
        }
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("GIT_")
        }
        env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary) / "repo"
            repo.mkdir()

            def git(*args):
                return subprocess.run(
                    ["git", "-C", str(repo), "-c", "core.autocrlf=true", *args],
                    env=env,
                    check=True,
                    capture_output=True,
                )

            git("init", "-q")
            # The attributes live at the repository root and name the fixtures
            # by their repository paths, under the native tree.
            (repo / ".gitattributes").write_bytes(
                (REPO_ROOT / ".gitattributes").read_bytes()
            )
            for relative, expected in fixtures.items():
                payload = (ROOT / relative).read_bytes()
                self.assertNotIn(b"\r\n", payload)
                self.assertEqual(hashlib.sha256(payload).hexdigest(), expected)
                # Conversion is a real integrity failure, not accepted equivalent data.
                self.assertNotEqual(
                    hashlib.sha256(payload.replace(b"\n", b"\r\n")).hexdigest(),
                    expected,
                )
                destination = repo / to_repo_path(relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
            git("add", ".gitattributes", *map(to_repo_path, fixtures))
            checkout = Path(temporary) / "checkout"
            git("checkout-index", "--all", f"--prefix={checkout.as_posix()}/")
            for relative, expected in fixtures.items():
                self.assertEqual(
                    hashlib.sha256(
                        (checkout / to_repo_path(relative)).read_bytes()
                    ).hexdigest(),
                    expected,
                )
            # A real negative checkout: without the byte-exact attributes the
            # platform conversion changes the hashes.
            (repo / ".gitattributes").write_bytes(b"")
            converted = Path(temporary) / "converted"
            git("checkout-index", "--all", f"--prefix={converted.as_posix()}/")
            for relative, expected in fixtures.items():
                payload = (converted / to_repo_path(relative)).read_bytes()
                self.assertIn(b"\r\n", payload)
                self.assertNotEqual(hashlib.sha256(payload).hexdigest(), expected)

    def test_manifest_local_embeds_still_resolve_to_the_transport_owner(self):
        pattern = re.compile(
            r'include_(?:str|bytes)!\(concat!\(\s*env!\("CARGO_MANIFEST_DIR"\),\s*"(/tests/transports/fixtures/[^"\n]+)"\s*\)\)',
        )
        counts = []
        for relative in SOURCES:
            paths = pattern.findall((TRANSPORTS / relative).read_text())
            counts.append(len(paths))
            for suffix in paths:
                with self.subTest(source=relative, fixture=suffix):
                    self.assertNotIn("..", PurePosixPath(suffix).parts)
                    self.assertTrue((TRANSPORTS / suffix.lstrip("/")).is_file())
        self.assertEqual(counts, [2, 1, 10])

    def test_benign_scalar_observations_are_not_rewritten(self):
        source = (TRANSPORTS / SOURCES[2]).read_text()
        self.assertIn(
            'assert_eq!(fixture["schema"], "agentx-error-components-v1");', source
        )
        self.assertIn('let cases = fixture["cases"].as_array().unwrap();', source)
        self.assertIn("assert_eq!(cases.len(), 14);", source)

    def test_every_relative_include_in_transports_resolves(self):
        includes = relative_includes(TRANSPORTS)
        self.assertGreaterEqual(len(includes), 4)
        for source, literal, target in includes:
            with self.subTest(source=source.relative_to(ROOT), literal=literal):
                self.assertTrue(
                    target.is_file(),
                    f"{literal} does not resolve to a committed file",
                )
                # Inside the repository; an include may reach the
                # repository's docs above the native tree.
                self.assertTrue(target.is_relative_to(REPO_ROOT))

    def test_replayed_record_contract_is_public_and_the_module_is_not(self):
        """Recorded-agent replay is cross-crate; its module is not.

        The engine's phase module (production) and capture tests both replay
        captured records through `TransportSink::replay_record`.
        That capability must be reachable at `http::sink` without publishing the
        `endpoint_dispatch` implementation module.
        """
        sink = (TRANSPORTS / "src/transports/http/sink.rs").read_text()
        dispatch = (
            TRANSPORTS / "src/transports/http/sink/endpoint_dispatch.rs"
        ).read_text()
        self.assertIn("pub(crate) mod endpoint_dispatch;", sink)
        self.assertNotIn("pub mod endpoint_dispatch;", sink)
        self.assertIn("pub use endpoint_dispatch::RecordReplayRequest;", sink)
        self.assertIn("pub struct RecordReplayRequest<'a> {", dispatch)
        self.assertNotIn("pub(crate) struct RecordReplayRequest", dispatch)
        self.assertIn("pub async fn replay_record(", dispatch)
        self.assertNotIn("pub(crate) async fn replay_record(", dispatch)

    def test_no_crate_reaches_into_the_private_dispatch_module(self):
        """The internal module path must not appear outside its owning crate."""
        offenders = []
        for source in sorted((ROOT / "crates").rglob("*.rs")):
            if source.is_relative_to(TRANSPORTS):
                continue
            if "sink::endpoint_dispatch" in source.read_text():
                offenders.append(str(source.relative_to(ROOT)))
        self.assertEqual(offenders, [])

    def test_replay_callers_use_the_published_path(self):
        callers = (
            ROOT / "crates/engine/src/phase/agent/model_call_replay.rs",
            ROOT
            / "crates/engine/src/capture/execute/capture/selected_outputs_tests.rs",
        )
        for caller in callers:
            with self.subTest(caller=caller.relative_to(ROOT)):
                text = caller.read_text()
                self.assertIn(
                    "crate::transports::http::sink::RecordReplayRequest", text
                )
                self.assertNotIn("sink::endpoint_dispatch", text)

    def test_cross_crate_includes_name_their_actual_owner(self):
        includes = {
            "src/transports/endpoint_binding/tests.rs": (
                "../../../../core/tests/transport_http_wire/fixtures/url_selection_oracle_62510dc2b.json",
                ROOT
                / "crates/core/tests/transport_http_wire/fixtures/url_selection_oracle_62510dc2b.json",
            ),
            "src/transports/http/sink/endpoint_dispatch/tests.rs": (
                "../agentx_error_component_capture.rs",
                TRANSPORTS
                / "src/transports/http/sink/agentx_error_component_capture.rs",
            ),
        }
        for relative, (literal, target) in includes.items():
            with self.subTest(source=relative):
                source = TRANSPORTS / relative
                self.assertIn(f'"{literal}"', source.read_text())
                self.assertTrue(target.is_file())
                self.assertEqual((source.parent / literal).resolve(), target.resolve())


if __name__ == "__main__":
    unittest.main()
