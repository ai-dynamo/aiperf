#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Manual pinned Harbor Verifier replay; no corpus is embedded or redistributed.

Run only after the native pinned50 ignored test has produced all 100 cases.
The verifier is the real pinned Harbor implementation. Its DockerEnvironment
provider is NOT used: exact-ID instrumentation replaces its Compose lifecycle.
"""

import argparse
import asyncio
import base64
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

HARBOR_PIN = "bf991e490394ef9c3250a6db2bc5cbda903cb4c3"
CORPUS_PIN = "86723674f04e4209ac479d0fb75d9d9f44b4377e"

# Keep verbatim in the report's methodology.
# The fenced-verifier causal chain: the capture-plane watcher fences
# the verifier mid-run (an infra failure of the capture plane, never a grading
# anomaly); the archive read then finds no written reward. The matcher
# below targets the documented current shape with ledger corroboration.
RETRY_POLICY = (
    "Native-arm replay retries a case at most once, only when the capture-plane "
    "watcher fenced the verifier and the attempt failed in the exact corroborated "
    "transient class, and never retries a recorded completed verifier outcome. "
    "Classes by fence shape: when the fence interrupts the verifier, it "
    "surfaces as the verbatim "
    "chain ('attempt failed: post-attempt Docker cleanup could not be confirmed; "
    "cleanup failed: attempt failed: attempt failed: Docker attempt failed; "
    "cleanup failed: post-attempt Docker cleanup could not be confirmed'); class "
    "'capture-fence-mid-run'. When the fence lands after the verifier, the "
    "verifier phase "
    "completes and its reward is read, and the fence's observable is the bare "
    "'post-attempt Docker cleanup could not be confirmed'; that text also follows "
    "an ordinary completed run with failed cleanup, so the bare shape is the "
    "transient class 'capture-fence-cleanup-uncertain' only with BOTH a ledger "
    "kill row attributed to the attempt's own CLI pid AND an unrecorded outcome "
    "(empty native.stdout.json); bare-without-kill-row is fail-closed. Every class "
    "requires the docker-attribution ledger kill row (a genuine verifier crash on "
    "a healthy plane never produces one). A case that flakes twice is recorded as "
    "infra-incomplete and excluded from the compared set with that typed reason, "
    "never forced. The Harbor arm has no equivalent transient class: its adapter "
    "drives plain Docker with exact-ID accounting and no helper channel. The "
    "published pinned-50 run was recorded "
    "under the matcher class 'reward-archive-readback' (dual-marker: "
    "'verifier evidence failed at reward archive' plus cleanup uncertainty); the "
    "driver admits all three classes so the published evidence stays validatable."
)
INFRA_INCOMPLETE_CLASSES = frozenset(
    {
        # The published pinned-50 evidence was recorded under this matcher
        # class; the driver admits it so that evidence stays validatable.
        "reward-archive-readback",
        # Mid-run fence, nested chain (see RETRY_POLICY).
        "capture-fence-mid-run",
        # Completed verifier + fence-tainted cleanup,
        # admitted only with kill-row corroboration and an unrecorded outcome.
        "capture-fence-cleanup-uncertain",
    }
)

# The native arm's route. "flat" is one plain
# `aiperf eval --task ...` per case; its published evidence
# stays validatable. "eval_run" is one `aiperf eval run`
# per case over the pinned lock.
NATIVE_ROUTES = frozenset({"flat", "eval_run"})
# The suite's typed infrastructure causes (`InfrastructureCause`).
EVAL_RUN_INFRA_CAUSES = frozenset(
    {
        "environment_open",
        "container_lost",
        "freeze_failed",
        "trajectory_storage",
    }
)
EVAL_RUN_RETRY_POLICY = (
    "Native-arm replay runs one `aiperf eval run` per case with "
    "`run.retry.max_trials: 2`: the suite itself retries a trial once, as a "
    "fresh trial, only when its execution carries the typed "
    "`infrastructure_failed` classification (causes environment_open, "
    "container_lost, freeze_failed, trajectory_storage); a scored execution is "
    "never retried, "
    "and in-place verification never reruns verify alone. A trial whose second "
    "execution is still infrastructure_failed is recorded as infra-incomplete "
    "with its typed cause and excluded from the compared set, never forced. "
    "Every execution's evidence stays in the case's run directory "
    "(run/trials/native/<instance>/rep-0/trial-<n>)."
)
# The `eval run` endpoint profile the native arm names.
EVAL_RUN_PROFILE = "native"


def native_route(native):
    """The native arm's route; evidence predating the field is the flat route."""
    route = native.get("route", "flat")
    if route not in NATIVE_ROUTES:
        raise ValueError("unknown native route")
    return route


def retry_policy(route):
    return EVAL_RUN_RETRY_POLICY if route == "eval_run" else RETRY_POLICY


def eval_run_raw_outcome(case_dir, instance):
    """A scored eval-run case's raw reward and image evidence, read from the
    suite's own artifacts (`results.jsonl` and the final attempt's
    `trial.json`), never from the harness's summary row."""
    run = case_dir / "run"
    rows = [
        json.loads(line)
        for line in (run / "results.jsonl").read_text().splitlines()
        if line
    ]
    if (
        len(rows) != 1
        or rows[0]["task_id"] != instance
        or rows[0]["status"] != "finished"
        or rows[0]["classification"]["kind"] != "scored"
    ):
        raise ValueError("eval run results are not one scored trial of the case")
    trial = run / "trials" / EVAL_RUN_PROFILE / instance / "rep-0"
    entries = list(trial.iterdir())
    if any(not re.fullmatch(r"trial-[0-9]{1,3}", path.name) for path in entries):
        raise ValueError("unexpected entry in the eval run trial directory")
    attempts = sorted((int(path.name.removeprefix("trial-")), path) for path in entries)
    if not attempts or [index for index, _ in attempts] != list(range(len(attempts))):
        raise ValueError("eval run attempt ordinals are not dense")
    image_id = json.loads((attempts[-1][1] / "trial.json").read_text())["image_id"]
    return {"reward": rows[0]["reward"]}, {"image_id": image_id}


def raw_native_outcome(native_root, row, route):
    """The raw CLI evidence a summary row must equal: (reward, image_evidence)."""
    case_dir = native_root / row["evidence_directory"]
    if route == "eval_run":
        return eval_run_raw_outcome(case_dir, row["instance_id"])
    raw = json.loads((case_dir / "native.stdout.json").read_text())
    return raw["reward"], raw["image_evidence"]


# Pinned source-backed provider behaviors, including every intentional divergence.
BEHAVIORS = {
    "image": "same pinned task environment/Dockerfile; explicit linux/amd64 build and frozen local image ID (instrumentation)",
    "workdir": "image Config.WorkingDir inherited, like Compose; patch explicitly cd /testbed",
    "environment": "image ENV inherited; task environment.env and verifier.env retained; no ambient env injected",
    "user": "image Config.User inherited; verifier.user selected, chmod/upload as root (docker_unix.py:80-109)",
    "resources": "task cpus/memory_mb limit, same AUTO->LIMIT policy (docker.py:507-526); storage not enforced",
    "network": "public Docker bridge, not Harbor's project-specific Compose bridge; DNS/network topology divergence",
    "timeouts": "task build/agent/verifier budgets bounded by host subprocess supervision; not Harbor asyncio/Compose lifecycle",
    "file_injection": "only environment build context; tests copied at Verifier.verify upload_dir; no solution upload",
    "logs": "private docker-cp snapshot, not Harbor trial's bind-mounted logs (trial.py:1884-1895); mounted=False",
    "exec": "bash -c like docker_unix.py:283; shell exit retained, nonzero verifier status is not mapped to zero",
    "cleanup": "exact captured IDs only, no Compose down/orphans/rmi-local/volume sweeps",
    "identity": "instrumented local-ID create/start check, not upstream attestation or byte-identical Harbor provider behavior",
}


def save(path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    path.chmod(0o600)


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        env=os.environ | {"GIT_NO_REPLACE_OBJECTS": "1", "GIT_NO_LAZY_FETCH": "1"},
        timeout=60,
    )


def verify_task(corpus, task_root, instance):
    prefix = f"datasets/swebench-verified/{instance}/"
    tree = git(corpus, "ls-tree", "-r", "-z", CORPUS_PIN, "--", prefix)
    expected = set()
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        header, name = entry.split(b"\t", 1)
        mode, kind, object_id = header.split()
        if kind != b"blob" or mode not in (b"100644", b"100755"):
            raise ValueError("unsupported pinned task entry")
        relative = name.decode().removeprefix(prefix)
        expected.add(relative)
        path = task_root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError("task entry is not a regular local file")
        if path.read_bytes() != git(corpus, "cat-file", "blob", object_id.decode()):
            raise ValueError("runtime task differs from pinned corpus")
    actual = {
        str(p.relative_to(task_root)) for p in task_root.rglob("*") if p.is_file()
    }
    if actual != expected:
        raise ValueError("runtime task member set differs from corpus")


def validate_native(native, pins):
    expected = {
        (row["instance_id"], mode, row["ordinal"])
        for row in pins["instances"]
        for mode in ["gold", "no-op"]
    }
    observed = [
        (row["instance_id"], row["mode"], row["ordinal"]) for row in native["cases"]
    ]
    if len(expected) != 100 or len(observed) != 100 or set(observed) != expected:
        raise ValueError("complete unique native pinned50 gold/no-op evidence required")
    if (
        native["selection"] != pins["selection"]
        or native["dataset_lock_sha256"] != pins["lock_digest"]
    ):
        raise ValueError("native selection/lock differs from pins")
    route = native_route(native)
    for row in native["cases"]:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", row["instance_id"]):
            raise ValueError("unsafe instance ID")
        if row["evidence_directory"] != f"{row['ordinal']:08}-{row['mode']}":
            raise ValueError("native case directory differs from identity")
        if "infra_incomplete" in row:
            admitted = (
                EVAL_RUN_INFRA_CAUSES
                if route == "eval_run"
                else INFRA_INCOMPLETE_CLASSES
            )
            if row["infra_incomplete"] not in admitted:
                raise ValueError("unknown infra-incomplete class")
            if row.get("trials") != 2:
                raise ValueError("infra-incomplete case must show exactly two attempts")
            if "reward" in row or "image_evidence" in row:
                raise ValueError(
                    "infra-incomplete case must not carry a completed outcome"
                )
            continue
        reward = row["reward"].get("reward")
        if (
            isinstance(reward, bool)
            or not isinstance(reward, (int, float))
            or not math.isfinite(reward)
        ):
            raise ValueError("native reward is not finite numeric evidence")


class ExactDockerEnvironment:
    """Only the environment operations the pinned Verifier consumes."""

    capabilities = SimpleNamespace(mounted=False)

    def __init__(self, root, task, os_value, revision):
        self.root = root
        self.task = task
        # Retained as Harbor environment interface surface (the pinned Verifier's
        # protocol), not because this adapter reads it.
        self.os = os_value
        self.default_user = task.config.verifier.user
        suffix = f"{os.getpid()}-{uuid.uuid4().hex}"
        self.image_tag = f"aiperf-swebench-{suffix}:local-{revision[:9]}"
        self.container_name = f"aiperf-swebench-{suffix}"
        self.image_id = None
        self.container_id = None
        self.deadline = None
        self.sequence = 0
        self.preexisting_ids = set()
        self.build_attempted = False
        self.create_attempted = False
        self.no_network_fixture = False

    def docker(self, args, *, timeout=60, check=True, capture=True):
        self.sequence += 1
        with (self.root / "docker-argv.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "sequence": self.sequence,
                        "owner_pid": os.getpid(),
                        "argv": args,
                        "image_id": self.image_id,
                        "container_id": self.container_id,
                    }
                )
                + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
        remaining = (
            timeout
            if self.deadline is None
            else min(timeout, self.deadline - time.monotonic())
        )
        if remaining <= 0:
            raise TimeoutError("grade deadline exhausted")
        if capture:
            output = subprocess.run(
                ["docker", *args], capture_output=True, timeout=remaining, check=False
            )
            if len(output.stdout) + len(output.stderr) > 1048576:
                raise ValueError("Docker control output exceeded bound")
        else:
            with (self.root / f"docker-{self.sequence:04}.log").open("wb") as log:
                output = subprocess.run(
                    ["docker", *args],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=remaining,
                    check=False,
                )
        if check and output.returncode:
            raise RuntimeError(
                f"Docker operation failed at receipt sequence {self.sequence}"
            )
        return output

    async def start(self):
        cfg = self.task.config.environment
        network = cfg.network_mode.value
        if network not in ("public", "no-network"):
            raise ValueError("adapter cannot enforce allowlist networking")
        for phase in [self.task.config.agent, self.task.config.verifier]:
            if phase.network_mode is not None and phase.network_mode.value != network:
                raise ValueError("adapter cannot enforce phase network transitions")
        if cfg.healthcheck or cfg.gpus or cfg.tpu or cfg.mcp_servers:
            raise ValueError("adapter does not support healthchecks/GPU/TPU/MCP")
        if any(self.task.paths.environment_dir.glob("*compose*.y*ml")):
            raise ValueError("adapter supports a single Dockerfile, not Compose")
        if any("$" in value for value in cfg.env.values()):
            raise ValueError("adapter refuses ambient environment substitutions")
        network_arg = (
            "none" if network == "no-network" or self.no_network_fixture else "bridge"
        )
        for kind, name in [
            ("image", self.image_tag),
            ("container", self.container_name),
        ]:
            if self.docker([kind, "inspect", name], check=False).returncode == 0:
                raise ValueError("refuse existing caller resource name")
        self.preexisting_ids = set(
            self.docker(["image", "ls", "--no-trunc", "--quiet"])
            .stdout.decode()
            .splitlines()
        )
        iid = self.root / "image.iid"
        self.build_attempted = True
        self.docker(
            [
                "build",
                "--platform",
                "linux/amd64",
                "--iidfile",
                str(iid),
                "--tag",
                self.image_tag,
                str(self.task.paths.environment_dir),
            ],
            timeout=self.task.config.environment.build_timeout_sec,
            capture=False,
        )
        image_id = iid.read_text().strip()
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
            raise ValueError("invalid emitted image identity")
        self.image_id = image_id
        image = json.loads(self.docker(["image", "inspect", self.image_tag]).stdout)[0]
        if (
            image["Id"] != image_id
            or image["Os"] != "linux"
            or image["Architecture"] != "amd64"
        ):
            raise ValueError("emitted/tagged image identity or platform mismatch")
        if cfg.workdir and cfg.workdir != image["Config"]["WorkingDir"]:
            raise ValueError(
                "authored workdir differs from image; adapter does not override it"
            )
        create = ["create", "--name", self.container_name, "--network", network_arg]
        if cfg.cpus is not None:
            create += ["--cpus", str(cfg.cpus)]
        if cfg.memory_mb is not None:
            create += ["--memory", f"{cfg.memory_mb}m"]
        for key, value in cfg.env.items():
            # Pinned SWE environment vars are literal: refusing substitutions avoids secrets.
            if "$" in value:
                raise ValueError(
                    "environment substitution is not supported in this manual adapter"
                )
            create += ["--env", f"{key}={value}"]
        create += [self.image_id, "sh", "-c", "sleep infinity"]
        self.create_attempted = True
        container_id = self.docker(create).stdout.decode().strip()
        if not re.fullmatch(r"[a-f0-9]{64}", container_id):
            raise ValueError("invalid created container identity")
        self.container_id = container_id
        self.docker(["start", self.container_id])
        actual = json.loads(
            self.docker(["container", "inspect", self.container_id]).stdout
        )[0]
        if actual["Image"] != self.image_id:
            raise ValueError("started container image drift")
        save(self.root / "started-container.json", actual)
        image = json.loads(self.docker(["image", "inspect", self.image_id]).stdout)[0]
        if image["Os"] != "linux" or image["Architecture"] != "amd64":
            raise ValueError("wrong task image platform")
        save(self.root / "image.json", image)
        await self.exec("mkdir -p /logs/verifier /logs/agent", user="root")

    async def exec(self, command, env=None, user=None, timeout_sec=None):
        args = ["exec"]
        effective_user = self.default_user if user is None else user
        if effective_user is not None:
            args += ["--user", str(effective_user)]
        for key, value in (env or {}).items():
            args += ["--env", f"{key}={value}"]
        args += [self.container_id, "bash", "-c", command]
        output = self.docker(
            args,
            timeout=timeout_sec or self.task.config.verifier.timeout_sec,
            check=False,
            capture=False,
        )
        return SimpleNamespace(return_code=output.returncode)

    async def upload_dir(self, source_dir, target_dir):
        await self.exec(f"mkdir -p {target_dir}", user="root")
        self.docker(["cp", f"{source_dir}/.", f"{self.container_id}:{target_dir}"])

    async def download_dir(self, source_dir, target_dir):
        target = Path(target_dir)
        self.docker(["cp", f"{self.container_id}:{source_dir}/.", str(target)])
        size = 0
        for path in target.rglob("*"):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError("unsafe verifier log entry")
            if path.is_file():
                size += path.stat().st_size
        if size > 134217728:
            raise ValueError(
                "verifier log snapshot exceeds bound; this is not a disk quota"
            )

    def cleanup(self):
        self.deadline = None
        failures = []
        # Reconcile a timed-out/failed create/build by its pre-recorded exact owned name.
        for attempted, kind, name, field in [
            (self.create_attempted, "container", self.container_name, "container_id"),
            (self.build_attempted, "image", self.image_tag, "image_id"),
        ]:
            if attempted and getattr(self, field) is None:
                observed = self.docker(
                    [kind, "inspect", "--format", "{{json .Id}}", name], check=False
                )
                if observed.returncode == 0:
                    setattr(self, field, json.loads(observed.stdout))
        if (
            self.container_id
            and self.docker(
                ["rm", "--force", self.container_id], check=False
            ).returncode
        ):
            failures.append("container")
        if self.image_id:
            # Do not delete another actor's content-addressed image. Remove only our tag then.
            target = (
                self.image_tag
                if self.image_id in self.preexisting_ids
                else self.image_id
            )
            if self.docker(["image", "rm", target], check=False).returncode:
                failures.append("image")
        postchecks = []
        for kind, identity in [
            ("container", self.container_id),
            ("image", self.image_tag),
        ]:
            if identity is None or (kind == "image" and self.image_id is None):
                continue
            observed = self.docker([kind, "inspect", identity], check=False)
            absent = observed.returncode != 0 and b"no such" in observed.stderr.lower()
            postchecks.append({"kind": kind, "identity": identity, "absent": absent})
            if not absent:
                failures.append(kind + "_postcheck")
        save(
            self.root / "cleanup.json",
            {
                "container_id": self.container_id,
                "image_id": self.image_id,
                "preexisting_image_retained": self.image_id in self.preexisting_ids,
                "failed_removals": failures,
                "postchecks": postchecks,
            },
        )
        if failures:
            raise RuntimeError("exact-owned cleanup failed")


async def run(args):
    if (
        os.environ.get("AIPERF_REAL_PARITY") != "1"
        or os.environ.get("AIPERF_E2E_PUBLIC_EGRESS") != "1"
    ):
        raise ValueError("manual public parity requires both explicit opt-ins")
    if git(args.harbor_repository, "rev-parse", "HEAD").decode().strip() != HARBOR_PIN:
        raise ValueError("Harbor source HEAD is not the required verifier pin")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.harbor_repository / "src"))
    from harbor.models.task.config import TaskOS
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths
    from harbor.verifier.verifier import Verifier

    source = args.harbor_repository / "src/harbor/verifier/verifier.py"
    if Path(sys.modules[Verifier.__module__].__file__).resolve() != source.resolve():
        raise ValueError("ambient Harbor verifier import refused")
    native = json.loads((args.native_root / "native-cases.json").read_text())
    pins = json.loads(args.pins.read_text())
    validate_native(native, pins)
    route = native_route(native)
    args.output_root.mkdir(mode=0o700)
    report = {
        "schema": "swebench-verifier-parity-v1",
        "status": "INCOMPLETE",
        "scope": "50 selected instances; not full500 or agent comparison",
        "fidelity": "instrumented_exact_id_docker_adapter_not_harbor_provider",
        "harbor_revision": HARBOR_PIN,
        "harbor_version": "0.23.0",
        "selection": pins["selection"],
        "dataset_lock_sha256": pins["lock_digest"],
        "provider_behaviors": BEHAVIORS,
        "native_route": route,
        "retry_policy": retry_policy(route),
        "cases": [],
    }
    save(args.output_root / "parity-report.json", report)
    for row in native["cases"]:
        directory = row["evidence_directory"]
        if not re.fullmatch(r"[0-9]{8}-(gold|no-op)", directory):
            raise ValueError("unsafe native case directory")
        if "infra_incomplete" in row:
            # Infra-incomplete case: excluded from the compared set with its typed
            # reason; the failed executions' evidence stays in the case's run
            # directory (eval_run) or the preserved <identity>.transient-N
            # directories beside the compared cases (flat).
            report["cases"].append(row | {"excluded": True})
            continue
        task_root = args.native_root / directory / row["instance_id"]
        raw_reward, raw_image_evidence = raw_native_outcome(
            args.native_root, row, route
        )
        if raw_reward != row["reward"] or raw_image_evidence != row["image_evidence"]:
            raise ValueError("native summary differs from raw CLI evidence")
        verify_task(args.corpus_repository, task_root, row["instance_id"])
        config = json.loads((task_root / "tests/config.json").read_text())
        patch = config["patch"] if row["mode"] == "gold" else ""
        if digest(patch.encode()) != row["patch_sha256"]:
            raise ValueError("submitted patches differ between verifier arms")
        case_root = args.output_root / directory
        case_root.mkdir(mode=0o700)
        task = Task(task_root)
        paths = TrialPaths(trial_dir=case_root / "trial")
        paths.mkdir()
        environment = ExactDockerEnvironment(
            case_root, task, TaskOS.LINUX, args.native_revision
        )
        base_pin = next(
            pin for pin in pins["instances"] if pin["instance_id"] == row["instance_id"]
        )

        def inspect_base(environment, base_pin):
            observed = environment.docker(
                [
                    "image",
                    "inspect",
                    "--format",
                    "{{json .Id}}",
                    base_pin["base_reference"],
                ]
            )
            if json.loads(observed.stdout) != base_pin["base_image_id"]:
                raise ValueError("base tag drift around Harbor replay")

        start = time.monotonic()
        try:
            inspect_base(environment, base_pin)
            await environment.start()
            inspect_base(environment, base_pin)
            encoded = base64.b64encode(patch.encode()).decode()
            apply = (
                "true"
                if not patch
                else f"cd /testbed && printf '%s' '{encoded}' | base64 -d | git apply -"
            )
            shell = f"test ! -e /tests/test.sh && test ! -e /tests/config.json && test ! -e /solution && {apply}"
            environment.default_user = task.config.agent.user
            result = await environment.exec(shell, timeout_sec=10)
            if result.return_code:
                raise ValueError("patch application/leakage audit failed")
            environment.default_user = task.config.verifier.user
            environment.deadline = time.monotonic() + task.config.verifier.timeout_sec
            grade_start = time.monotonic()
            reward = (
                await Verifier(
                    task=task, trial_paths=paths, environment=environment
                ).verify()
            ).rewards
            grade_wall = time.monotonic() - grade_start
            if not reward or any(
                not isinstance(value, (int, float)) or not math.isfinite(value)
                for value in reward.values()
            ):
                raise ValueError("Harbor did not produce finite reward")
            match = reward == row["reward"]
            report["cases"].append(
                row
                | {
                    "harbor_reward": reward,
                    "identical": match,
                    "harbor_image_id": environment.image_id,
                    "harbor_verifier_wall_seconds": grade_wall,
                    "harbor_end_to_end_wall_seconds": time.monotonic() - start,
                }
            )
            if not match:
                # A divergence between completed verifier outcomes on identical patch
                # bytes is the finding this run exists to surface. Record and
                # continue: the full per-case table is the evidence. The terminal
                # status reports DIVERGENT, never PASS, when any case disagrees.
                print(
                    f"DIVERGENCE {directory} {row['instance_id']}: "
                    f"native={row['reward']} harbor={reward}",
                    flush=True,
                )
        except Exception:
            report["status"] = "FAIL"
            raise
        finally:
            try:
                environment.cleanup()
            finally:
                save(args.output_root / "parity-report.json", report)
    compared = [case for case in report["cases"] if not case.get("excluded")]
    excluded = [case for case in report["cases"] if case.get("excluded")]
    retried = [case for case in compared if case.get("retried_after_transient")]
    report["methodology"] = {
        "retry_policy": retry_policy(route),
        "compared_cases": len(compared),
        "infra_excluded_cases": len(excluded),
        "transient_retries": {
            "count": len(retried),
            "class_note": (
                "each retried execution's typed classification is recorded in the "
                "case's run/journal.jsonl; the exclusion rows carry their causes "
                "inline below"
                if route == "eval_run"
                else "each retried attempt's transient class is recorded in that "
                "attempt's preserved transient-class.json; the exclusion rows "
                "carry their classes inline below"
            ),
            "rate_of_selected_cases": len(retried) / len(native["cases"]),
            "instances": [case["evidence_directory"] for case in retried],
        },
        "infra_exclusions": [
            {
                "evidence_directory": case["evidence_directory"],
                "infra_incomplete": case["infra_incomplete"],
                "trials": case["trials"],
            }
            for case in excluded
        ],
        "transient_evidence_naming": (
            "failed executions preserved as run/trials/native/<instance>/rep-0/trial-<n> "
            "inside each case's evidence directory"
            if route == "eval_run"
            else "failed attempts preserved as <evidence_directory>.transient-N beside the "
            "compared cases in the native evidence root"
        ),
    }
    if excluded:
        report["scope"] += (
            f"; {len(excluded)} of {len(native['cases'])} cases excluded as "
            "infra-incomplete (see methodology.infra_exclusions)"
        )
    divergent = [case for case in compared if case.get("identical") is False]
    report["methodology"]["divergent_cases"] = [
        {
            "evidence_directory": case["evidence_directory"],
            "instance_id": case["instance_id"],
            "mode": case["mode"],
            "native_reward": case["reward"],
            "harbor_reward": case["harbor_reward"],
        }
        for case in divergent
    ]
    if divergent:
        report["scope"] += (
            f"; {len(divergent)} of {len(compared)} compared cases diverge "
            "(see methodology.divergent_cases)"
        )
    # PASS only when every compared case agrees; divergences are reported, never hidden.
    report["status"] = "DIVERGENT" if divergent else "PASS"
    save(args.output_root / "parity-report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in [
        "native-root",
        "output-root",
        "pins",
        "corpus-repository",
        "harbor-repository",
    ]:
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--native-revision", required=True)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
