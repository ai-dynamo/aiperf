# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packaging contracts for the native ``aiperf-mock-server``."""

from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestNativeMockServerPackaging:
    """Every mock-server image, manifest, and CI lane runs the native binary."""

    def test_mock_server_image_builds_only_native_owner(self):
        dockerfile = (_REPO_ROOT / "dev/deploy/Dockerfile.mock-server").read_text(
            encoding="utf-8"
        )
        assert (
            "cargo build --locked --release -p aiperf-mock-server "
            "--bin aiperf-mock-server"
        ) in dockerfile
        runtime = dockerfile.split(" AS runtime\n", 1)[1]
        assert (
            "COPY --from=builder /mock-bin/aiperf-mock-server "
            "/usr/local/bin/aiperf-mock-server"
        ) in runtime
        assert 'ENTRYPOINT ["/usr/local/bin/aiperf-mock-server"]' in runtime
        assert (
            "COPY crates/workloads/assets/dataset_synthesis/shakespeare.txt /app/shakespeare.txt"
            in runtime
        )
        assert "COPY --from=builder /mock-notices/ /legal/cargo/" in runtime
        assert "COPY tools/generate_cargo_notices.py" in dockerfile
        assert "--message-format=json > /mock-build.jsonl" in dockerfile
        assert "AIPERF_MOCK_CORPUS_PATH=/app/shakespeare.txt" in runtime
        assert "MOCK_SERVER_FAST=true" in runtime
        assert "MOCK_SERVER_NO_TOKENIZER=true" in runtime
        assert "USER 1000:1000" in runtime
        assert "python" not in runtime.lower()
        assert "pip install" not in dockerfile
        assert "COPY src" not in dockerfile

    @pytest.mark.parametrize(
        "workflow",
        [
            "rust-kubernetes-tests.yml",
            "rust-kubernetes-chaos-tests.yml",
            "rust-kubernetes-audit-tests.yml",
        ],
    )
    def test_kubernetes_ci_selects_native_runtime(self, workflow):
        from ruamel.yaml import YAML

        document = YAML(typ="safe").load(
            (_REPO_ROOT.parent / ".github/workflows" / workflow).read_text(
                encoding="utf-8"
            )
        )
        steps = [
            step
            for job in document["jobs"].values()
            for step in job.get("steps", [])
            if step.get("name") == "Build mock server image"
        ]
        assert len(steps) == 1
        step = steps[0]
        assert step["with"]["file"] == "rust/dev/deploy/Dockerfile.mock-server"
        assert step["with"]["target"] == "runtime"
        assert step["with"]["load"] is True
        assert not step["with"].get("push", False)
        assert step["timeout-minutes"] >= 20

    def test_dev_manifest_preserves_effective_native_config(self):
        from ruamel.yaml import YAML

        documents = YAML(typ="safe").load_all(
            (_REPO_ROOT / "dev/deploy/mock-server.yaml").read_text(encoding="utf-8")
        )
        deployment = next(doc for doc in documents if doc["kind"] == "Deployment")
        container = deployment["spec"]["template"]["spec"]["containers"][0]
        assert {item["name"]: item["value"] for item in container["env"]} == {
            "MOCK_SERVER_HOST": "0.0.0.0",
            "MOCK_SERVER_FAST": "true",
            "MOCK_SERVER_NO_TOKENIZER": "true",
            "MOCK_SERVER_WORKERS": "8",
        }
        assert "args" not in container
        assert "command" not in container
