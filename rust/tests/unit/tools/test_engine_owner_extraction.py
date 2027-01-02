# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source contracts for the engine crate; not native execution evidence."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_native_transport_validation_accepts_only_endpoint_profile_scope() -> None:
    source = (ROOT / "crates/engine/src/request/native_transport.rs").read_text()
    assert "pub trait NativeTransportExecution" in source
    assert "profiles: &EndpointProfileSet<'_>" in source
    assert "RunContext" not in source
    source = (ROOT / "crates/workloads/src/input/dataset_input.rs").read_text()
    assert "AIPerfRegistry" not in source
    assert "LoaderRegistry" in source


def test_core_request_execution_uses_the_observer_seam() -> None:
    # `core`'s request execution reports through the observer interface and never
    # names the results-side metrics observer, so the core closure stays free of
    # `aiperf-results`.
    inference = tomllib.loads((ROOT / "crates/core/Cargo.toml").read_text())
    assert "aiperf-results" not in inference["dependencies"]
    source = (ROOT / "crates/core/src/request_execution/measure.rs").read_text()
    assert "observer: &(impl ReportObserver + ?Sized)" in source
    assert "NativeMetricsObserver" not in source


def test_source_fixture_payloads_follow_the_consuming_owners() -> None:
    expected = {
        # Input preparation lives in `aiperf_workloads::input`, so its fixtures
        # live with the workloads input suites.
        "crates/workloads/tests/input/fixtures": (
            "recorded_agent_replay",
            "recorded_agent_session_import",
            "graph_inspection",
        ),
    }
    for base, names in expected.items():
        for name in names:
            assert (ROOT / base / name).exists(), (base, name)
    for name in ("pinassist_2turn.yaml", "pinassist_2turn_slow_safety.yaml"):
        assert (ROOT / f"crates/engine/tests/graph/fixtures/{name}").exists()
    assert (
        ROOT
        / "crates/workloads/tests/phase_decision/fixtures/agentx_return_child_gather_oracle.json"
    ).exists()
    adapter = ROOT / "crates/engine/tests/transports/fixtures"
    for name in (
        "sglang",
        "agentx_error_components.json",
        "agentx_parser_inclusive_7f5",
    ):
        assert (adapter / name).exists()


def test_literal_includes_resolve_within_the_engine_crate() -> None:
    for source in (ROOT / "crates/engine/src").rglob("*.rs"):
        for path in re.findall(
            r'include_(?:str|bytes)!\(\s*"([^"\n]+)"\s*\)', source.read_text()
        ):
            assert (source.parent / path).is_file(), (source, path)


def test_request_unit_probes_exist_without_a_self_test_util_feature() -> None:
    source = (ROOT / "crates/engine/src/request.rs").read_text()
    assert '#[cfg(any(test, feature = "test-util"))]\npub mod capture_probes;' in source
