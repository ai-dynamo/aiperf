#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nightly aiperf integration-suite runner and gate.

CI's Rust gates compile the CLI's explicit test entrypoints but primarily
execute ``e2e`` and ``dry_run``. This tool gives the remaining process-level
suites a nightly lane while preserving logical suite identities:

* ``enumerate`` — list host-applicable modules registered in
  ``tests/integration.rs``, plus the standalone entrypoints (``dry_run``)
  that this lane actually runs. Only explicit positive OS cfgs can exclude
  a registration; unavailable suites are reported as not executed, never
  PASS or helper coverage. Feature cfgs and unfamiliar cfg expressions
  remain enumerated, so a missing feature can never silently shrink the
  sweep. Suites with their own always-on lane (``EXTERNALLY_OWNED_SUITES``
  — ``e2e``, owned by the per-push sharded lane ``rust-e2e-tests.yml``) are
  never enumerated: a single-job sweep of ``e2e`` needs ~5.6 h on this
  org's 2-vCPU hosted runner (256 of 1445 tests inside the 3600s per-suite
  timeout at ``--test-threads=4``), beyond the
  GitHub-hosted 6 h job cap once the build is included, so this lane can
  only ever record the wedge. They are reported as externally owned, never
  PASS.
* ``run`` — build the selected test entrypoints once (``--only`` scopes the
  producer too), list compiled integration members, then execute each logical
  suite in a fresh process using exact test-name filters. Keep per-suite logs
  and machine-readable ``results.json`` without compiling a separate binary
  for every suite. Zero executions are never a pass. A compiled module whose
  complete membership carries the serial timing marker and is selected by the
  hard native-unit serial executor records ``serial-owned`` instead: it was
  not executed here. Missing features, partial ownership and ordinary ignores
  still record ``vacuous``.
* ``gate`` — verify ``results.json`` and write a per-suite markdown report.
  There is no known-failures manifest and no tolerated red: every suite is
  expected to pass on every sweep. Exit 1 when:

  - any suite failed/timed out/could not run, or
  - any suite without complete hard serial ownership executed zero tests
    (wedged before any libtest summary, harness error — zero coverage is
    never a pass), or
  - any enumerated suite has no result (incomplete run).

  Serial ownership is revalidated against source markers, exact recorded
  compiled members and the current hard Make executor; it contributes no PASS
  count. A scoped feature-variant pass (the nightly lane's
  declaration-retention fixture pass) runs a ``--only`` subset by
  design; its gate passes ``--allow-incomplete``, which relaxes ONLY the
  incomplete-run check — every other check still applies to the suites that
  ran, and the primary full-sweep pass never uses the flag.
* ``shards`` — partition the sorted enumeration into a deterministic shard
  matrix for the CI lane: suites are round-robined over the shards by
  sorted position. The partition is a pure function of the enumeration, and
  every job of a workflow run checks out the same SHA, so the plan job,
  every shard, and the merge job compute the identical assignment. A suite
  added to ``tests/integration.rs`` joins a shard automatically — no
  workflow edit, no silent coverage gap. The CI lane passes
  ``--max-batches`` with its own static batch-step count, so an enumeration
  that outgrows the workflow's batch steps fails here, at plan time, with the
  over-capacity shard named — instead of leaving suites unrun for the merge
  gate's incomplete-run check to catch a shard cycle later.
* ``merge`` — union per-shard ``results.json`` into one results directory
  for the single full-sweep ``gate``. Fails on a missing or corrupt shard
  payload, a suite reported by more than one shard, or a result naming a
  suite outside the enumeration, and still writes the partial union so the
  gate report shows exactly what was lost. Shards never gate
  themselves; the merged gate runs WITHOUT ``--allow-incomplete``, so a
  suite dropped from every shard — or from a shard whose artifact never
  uploaded — fails the lane instead of passing silently.

The gate semantics above are the single source of truth; the workflow
references this docstring rather than restating them.

The tool is stdlib-only and mode-agnostic: the lane picks debug/release/release_fat_lto and the
feature set via flags.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

if __package__:
    from .build_input_freshness import BuildInputGate, FreshnessError
    from .cargo_test_suites import select_tests
    from .native_executable_snapshot import (
        ExecutableSnapshot,
        producer_provenance,
        run_command,
        select_cargo_binary,
    )
else:
    # Direct -I execution needs the explicitly selected sibling tool source,
    # not ambient cwd/PYTHONPATH injection.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_input_freshness import BuildInputGate, FreshnessError
    from cargo_test_suites import select_tests
    from native_executable_snapshot import (
        ExecutableSnapshot,
        producer_provenance,
        run_command,
        select_cargo_binary,
    )

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = REPO_ROOT / "crates" / "aiperf" / "tests"
CARGO_MANIFEST = REPO_ROOT / "Cargo.toml"

TEST_RESULT_RE = re.compile(
    r"test result: (?:ok|FAILED)\."
    r" (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out"
    r"(?:; finished in ([\d.]+)s)?"
)
# Verdicts recorded in results.json.
PASS = "pass"
FAIL = "fail"
VACUOUS = "vacuous"
TIMEOUT = "timeout"
ERROR = "error"
SERIAL_OWNED = "serial-owned"
SERIAL_MARKER = (
    '#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]'
)
# Suites with their own always-on lane are never enumerated here: re-running
# them in this lane is redundant coverage, and reporting them requires an
# execution this lane cannot provide. `e2e` is the standing case:
# .github/workflows/rust-e2e-tests.yml runs the suite on main pushes that touch
# its own path list and on the fork-PR `pull-request/*` mirror pushes (12
# sharded debug jobs at --test-threads=1 plus the serial timing tier, under the
# CI deadline scale). It does NOT run automatically on a same-repo pull request
# that changes only product code: its `pull_request` trigger matches only the
# lane's own tooling, so such a PR gets no e2e execution until it merges
# (workflow_dispatch can run it from the branch before then). A PR that also
# edits one of those tooling paths does trigger it, which is the only automatic
# PR coverage this lane gets. A single-job debug sweep cannot fit any
# GitHub-hosted job: measured 256 of 1445 tests inside the 3600s per-suite
# timeout at --test-threads=4 on the 2-vCPU hosted runner — ~5.6 h of
# suite time before the build, over the 6 h job cap. A wedged sweep records
# 0 executed tests, and the ZERO-EXECUTION gate exists to un-camouflage it.
EXTERNALLY_OWNED_SUITES = {
    "e2e": (
        "owned by the per-push lane .github/workflows/rust-e2e-tests.yml "
        "(12 sharded debug jobs + serial timing tier on main pushes that touch "
        "its path list and on fork-PR mirror pushes; a same-repo pull request "
        "that changes only product code does not reach it automatically); a "
        "single-job sweep needs ~5.6 h on the 2-vCPU hosted runner "
        "(256 of 1445 tests in the 3600s per-suite timeout at "
        "--test-threads=4), beyond the "
        "per-suite timeout and the GitHub-hosted 6 h job cap"
    ),
}


@dataclass
class SuiteResult:
    suite: str
    verdict: str
    passed: int = 0
    failed: int = 0
    ignored: int = 0
    measured: int = 0
    filtered_out: int = 0
    seconds: float = 0.0
    exit_code: int | None = None
    note: str = ""
    serial_tests: list[str] = field(default_factory=list)


def is_serial_owned(suite: str, members: list[str]) -> bool:
    """Prove complete compiled membership has an explicit hard serial executor."""
    if (
        not re.fullmatch(r"[a-z0-9_]+", suite)
        or not isinstance(members, list)
        or not members
        or any(not isinstance(name, str) for name in members)
    ):
        return False
    source = TESTS_DIR / "integration" / f"{suite}.rs"
    if not source.is_file():
        return False
    declared = []
    for attributes, name in re.findall(
        r"(?m)^((?:[ \t]*#\[[^\n]*\][ \t]*\n)+)"
        r"[ \t]*(?:async[ \t]+)?fn[ \t]+([a-zA-Z0-9_]+)\(",
        source.read_text(encoding="utf-8"),
    ):
        if not re.search(r"#\[(?:tokio::)?test(?:\([^\]]*\))?\]", attributes):
            continue
        if _excluded_platform_cfg(attributes) is not None:
            continue
        if SERIAL_MARKER not in attributes:
            return False
        declared.append(f"{suite}::{name}")
    if sorted(declared) != sorted(members) or len(set(members)) != len(members):
        return False
    try:
        selection = subprocess.run(
            [
                "make",
                "--no-print-directory",
                "--dry-run",
                "test-native-unit-timing-serial",
            ],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if selection.returncode != 0:
        return False
    selectors = []
    for line in selection.stdout.splitlines():
        try:
            arguments = shlex.split(line)
            script = arguments.index("tools/cargo_test_suites.py")
            boundary = arguments.index("--", script)
            harness = arguments[script + 1 : boundary]
            cargo = arguments[boundary + 1 :]
            if (
                len(harness) % 2 != 0
                or any(
                    option not in {"--suite", "--test-threads"}
                    for option in harness[::2]
                )
                or harness.count("--test-threads") != 1
                or harness[harness.index("--test-threads") + 1] != "1"
                or any(
                    flag in cargo
                    for flag in ("--no-run", "--list", "--", "--all-features")
                )
                or "test" not in cargo
                or cargo.count("-p") != 1
                or cargo[cargo.index("-p") + 1] != "aiperf"
                or cargo.count("--test") != 1
                or cargo[cargo.index("--test") + 1] != "integration"
                or cargo.count("--features") != 1
                or cargo[cargo.index("--features") + 1] != "test-util"
            ):
                continue
            selectors.extend(
                harness[index + 1]
                for index, argument in enumerate(harness)
                if argument == "--suite"
            )
        except (ValueError, IndexError):
            continue
    return all(
        any(
            name == selector or name.startswith(f"{selector}::")
            for selector in selectors
        )
        for name in members
    )


def _excluded_platform_cfg(attributes: str) -> str | None:
    """Prove an OS exclusion without excusing missing features or unknown cfgs."""
    host = {"linux": "linux", "darwin": "macos", "win32": "windows"}.get(sys.platform)
    if host is None:
        return None
    for expression in re.findall(r"#\[cfg\(([^\n]*)\)\]", attributes):
        expression = expression.strip()
        if expression.startswith("all(") and expression.endswith(")"):
            inner = expression[4:-1]
            if "(" in inner or ")" in inner:
                continue
            terms = [term.strip() for term in inner.split(",")]
        else:
            terms = [expression]
        for term in terms:
            unavailable = (term == "windows" and host != "windows") or (
                term == "unix" and host == "windows"
            )
            target = re.fullmatch(r'target_os\s*=\s*"([a-z0-9_]+)"', term)
            if unavailable or (target is not None and target[1] != host):
                return f"cfg({expression})"
    return None


def platform_excluded_suites() -> dict[str, str]:
    """Exclude only registrations proven unavailable by a positive host-OS cfg."""
    entrypoint = TESTS_DIR / "integration.rs"
    if not entrypoint.is_file():
        return {}
    source = entrypoint.read_text(encoding="utf-8")
    excluded = {}
    for attributes in re.findall(
        r"(?m)^((?:[ \t]*#\[[^\n]*\][ \t]*\n)+)[ \t]*mod [a-z0-9_]+;",
        source,
    ):
        path = re.search(r'#\[path = "integration/([a-z0-9_]+)\.rs"\]', attributes)
        if path is None:
            continue
        condition = _excluded_platform_cfg(attributes)
        if condition is not None:
            excluded[path[1]] = condition
    return excluded


def platform_exclusion_notes() -> list[str]:
    """Keep unavailable-platform evidence separate from passed or helper suites."""
    return [
        f"not executed on {sys.platform} (not PASS): {suite} requires {condition}"
        for suite, condition in sorted(platform_excluded_suites().items())
    ]


def external_ownership_notes() -> list[str]:
    """Report externally owned entrypoints as not executed here, never PASS."""
    return [
        f"not executed here (not PASS): {suite} is {reason}"
        for suite, reason in sorted(EXTERNALLY_OWNED_SUITES.items())
        if (TESTS_DIR / f"{suite}.rs").is_file()
    ]


def exclusion_notes() -> list[str]:
    """Every not-executed note: platform-unavailable and externally owned."""
    return platform_exclusion_notes() + external_ownership_notes()


def enumerate_suites() -> tuple[list[str], list[str]]:
    """Keep logical suite identities while sharing explicitly registered binaries."""
    entrypoint = TESTS_DIR / "integration.rs"
    registered = set(
        re.findall(
            r'#\[path = "integration/([a-z0-9_]+)\.rs"\]',
            entrypoint.read_text(encoding="utf-8"),
        )
    )
    # `e2e` is not a standalone candidate: it is externally owned and is
    # subtracted below, so listing it here would only ever be removed again.
    standalone = {"dry_run"} if (TESTS_DIR / "dry_run.rs").is_file() else set()
    files = {path.stem for path in (TESTS_DIR / "integration").glob("*.rs")}
    applicable = registered - set(platform_excluded_suites())
    suites = (applicable | standalone) - set(EXTERNALLY_OWNED_SUITES)
    return sorted(suites), sorted(files - registered)


def suite_selector(suite: str, listing: str) -> list[str]:
    """Select exact members: libtest substring filters also match suffix modules."""
    if suite in {"e2e", "dry_run"}:
        return ["--test", suite, "--"]
    names = select_tests(listing, [suite])
    return ["--test", "integration", "--", "--exact", *names]


def cargo_test_base(profile: str, features: str) -> list[str]:
    """Construct the shared producer and per-suite Cargo command with its profile."""
    cmd = [
        "cargo",
        "test",
        "--locked",
        "--manifest-path",
        str(CARGO_MANIFEST),
        "-p",
        "aiperf",
    ]
    if profile == "release":
        cmd.append("--release")
    elif profile == "release_fat_lto":
        cmd += ["--profile", "release_fat_lto"]
    if features:
        cmd += ["--features", features]
    return cmd


def cmd_enumerate(_args: argparse.Namespace) -> int:
    suites, helpers = enumerate_suites()
    for suite in suites:
        print(suite)
    for helper in helpers:
        print(f"# excluded helper module: {helper}", file=sys.stderr)
    for note in exclusion_notes():
        print(f"# {note}", file=sys.stderr)
    print(f"# {len(suites)} suites", file=sys.stderr)
    return 0


def partition_suites(suites: list[str], count: int) -> list[tuple[str, list[str]]]:
    """Deterministic shard assignment over the sorted enumeration.

    Suites are round-robined over ``count`` batch shards by sorted position.
    The partition is a pure function of the sorted enumeration, so every job
    of one workflow run computes the identical assignment. Empty batch shards
    (a count above what the suite list can fill) are omitted rather than
    emitted with an empty ``--only``, which ``run`` would read as the full
    sweep.
    """
    if count < 1:
        raise ValueError(f"shard count must be >= 1, got {count}")
    buckets: list[list[str]] = [[] for _ in range(count)]
    for index, suite in enumerate(suites):
        buckets[index % count].append(suite)
    return [
        (f"batch-{index}", bucket) for index, bucket in enumerate(buckets, 1) if bucket
    ]


def cmd_shards(args: argparse.Namespace) -> int:
    suites, _helpers = enumerate_suites()
    try:
        shards = partition_suites(suites, args.count)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    # Self-audit: the partition must be exact — disjoint and covering. The
    # merge job's gate re-proves coverage against its own enumeration,
    # but a partition bug must fail here, at the source.
    assigned = [suite for _name, members in shards for suite in members]
    if sorted(assigned) != sorted(suites) or len(set(assigned)) != len(assigned):
        print(
            f"error: shard partition is not an exact cover of the enumeration: {shards}",
            file=sys.stderr,
        )
        return 2
    if args.max_batches is not None:
        # Fail at plan time, naming the shard, when the enumeration outgrows
        # the workflow's static batch steps. Without this guard an
        # over-capacity shard silently stops after the last static step and
        # only the merge gate's incomplete-run check catches the unrun
        # suites — a night later, with the capacity shortfall unnamed.
        over = [
            (name, -(-len(members) // args.batch_size))
            for name, members in shards
            if -(-len(members) // args.batch_size) > args.max_batches
        ]
        if over:
            detail = ", ".join(f"{name} needs {count}" for name, count in over)
            print(
                f"error: shard batch count exceeds the workflow's "
                f"{args.max_batches} static batch steps ({detail}) — add batch "
                "steps to the workflow or raise --count",
                file=sys.stderr,
            )
            return 2
    matrix = {
        "include": [
            {
                "name": name,
                "only": ",".join(members),
                # Per-shard batch count so the workflow's static
                # batch steps beyond this are skipped instead of re-uploading.
                "batches": -(-len(members) // args.batch_size),
            }
            for name, members in shards
        ]
    }
    # Single-line JSON: the workflow forwards stdout verbatim into
    # GITHUB_OUTPUT and fromJSON().
    print(json.dumps(matrix, separators=(",", ":")))
    for name, members in shards:
        print(f"# shard {name}: {len(members)} suites", file=sys.stderr)
    print(f"# {len(suites)} suites across {len(shards)} shards", file=sys.stderr)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    suites, helpers = enumerate_suites()
    for note in exclusion_notes():
        print(f"# {note}", file=sys.stderr)
    # Keep the lane log self-auditing: if the enumeration heuristic ever
    # drifts, the dropped suites are visible here, not only in `enumerate`.
    if helpers:
        print(
            f"# excluded helper modules: {', '.join(helpers)}",
            file=sys.stderr,
        )
    if args.only:
        wanted = set(args.only.split(","))
        unknown = wanted - set(suites)
        if unknown:
            # An externally owned suite is not "unknown": name its owning
            # lane instead of reporting it as a typo-class error.
            owned = sorted(unknown & set(EXTERNALLY_OWNED_SUITES))
            for name in owned:
                print(
                    f"error: --only names `{name}`, which is externally owned "
                    "and never runs in this lane (see the ownership note above)",
                    file=sys.stderr,
                )
            rest = sorted(unknown - set(owned))
            if rest:
                print(
                    f"error: --only names unknown suites: {rest}",
                    file=sys.stderr,
                )
            return 2
        suites = [s for s in suites if s in wanted]

    results_dir: Path = args.results_dir
    logs_dir = results_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, SuiteResult] = {}
    if args.batch is not None:
        # Resume the shard's cumulative results.json so each
        # workflow batch step runs only suites with no recorded result and
        # the per-batch artifact upload retains them even when a later step
        # is force-killed. The resumed results are SAME-RUN scratch reuse
        # only: the workflow keeps the results dir outside the restored
        # rust-cache target/ tree and batch 1 clears it, because a stale
        # results.json from a previous run/revision would skip fresh suites
        # into an undetectable green.
        results_path = results_dir / "results.json"
        if results_path.is_file():
            results = _load_results_payload(results_path)
        suites = _select_pending(suites, results, args.batch)
        if not suites:
            print("[batch] no pending suites; nothing to do", flush=True)
            return 0

    # Build the selected suites once, without expanding a scoped fat-LTO pass
    # into a fat-LTO build of every integration target.
    entrypoints = {
        suite if suite in {"e2e", "dry_run"} else "integration" for suite in suites
    }
    build_targets = (
        [value for target in sorted(entrypoints) for value in ("--test", target)]
        if args.only
        else ["--tests"]
    )
    build_cmd = (
        cargo_test_base(args.profile, args.features)
        + build_targets
        + [
            "--no-run",
            "--message-format=json-render-diagnostics",
        ]
    )
    build_log = results_dir / "build.log"
    artifact_log = results_dir / "build-artifacts.jsonl"
    print(f"[build] {' '.join(build_cmd)}", flush=True)
    # Source/target custody spans the producer AND the complete sweep; the
    # independently owned executable snapshot consumes its verified verdict.
    with BuildInputGate(build_cmd, cwd=REPO_ROOT) as gate:
        before = producer_provenance(build_cmd, cwd=REPO_ROOT)
        with build_log.open("wb") as diagnostics, artifact_log.open("wb") as artifacts:
            build_status = run_command(
                build_cmd, cwd=REPO_ROOT, stdout=artifacts, stderr=diagnostics
            )
        if build_status != 0:
            gate.abort()
            for suite in suites:
                results[suite] = SuiteResult(
                    suite=suite,
                    verdict=ERROR,
                    note=f"test build failed; see {build_log.name}",
                )
            _write_results(results_dir, results)
            print(f"[build] FAILED (exit {build_status}); see {build_log}", flush=True)
            return 0  # results complete; the gate owns the verdict

        verdict = gate.producer_completed(artifact_log, build_status)
        producer = producer_provenance(
            build_cmd, cwd=REPO_ROOT, artifact_log=artifact_log, freshness_gate=verdict
        )
        for field in ("cwd", "observed_head", "observed_worktree", "cargo_lock_sha256"):
            if producer[field] != before[field]:
                raise ValueError(
                    f"producer input changed during nightly build: {field}"
                )
        with ExecutableSnapshot(
            select_cargo_binary(artifact_log), producer=producer
        ) as snapshot:
            (results_dir / "executable-snapshot.json").write_text(
                json.dumps(snapshot.manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            status = _run_suites(args, suites, results_dir, logs_dir, results, snapshot)
        if status != 0 or any(result.verdict != PASS for result in results.values()):
            gate.abort()
        return status


def _run_suites(
    args: argparse.Namespace,
    suites: list[str],
    results_dir: Path,
    logs_dir: Path,
    results: dict[str, SuiteResult],
    snapshot: ExecutableSnapshot,
) -> int:
    listing = ""
    listing_error: str | None = None
    if any(suite not in {"e2e", "dry_run"} for suite in suites):
        listing_path = logs_dir / "integration-list.log"
        command = cargo_test_base(args.profile, args.features) + [
            "--test",
            "integration",
            "--",
            "--list",
        ]
        with listing_path.open("wb") as handle:
            status = run_command(
                command,
                cwd=REPO_ROOT,
                env=snapshot.environment(),
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
        if status != 0:
            listing_error = f"test listing failed; see {listing_path.name}"
            if status in (130, 143):
                return status
        else:
            listing = listing_path.read_text(encoding="utf-8", errors="replace")
    for index, suite in enumerate(suites, 1):
        if listing_error is not None and suite not in {"e2e", "dry_run"}:
            results[suite] = SuiteResult(suite=suite, verdict=ERROR, note=listing_error)
            _write_results(results_dir, results)
            continue
        try:
            selector = suite_selector(suite, listing)
        except ValueError as error:
            results[suite] = SuiteResult(suite=suite, verdict=VACUOUS, note=str(error))
            _write_results(results_dir, results)
            continue
        cmd = cargo_test_base(args.profile, args.features) + selector
        cmd += [f"--test-threads={args.threads}"]
        log_path = logs_dir / f"{suite}.log"
        print(f"[{index}/{len(suites)}] {suite} ...", flush=True)
        started = time.monotonic()
        with log_path.open("wb") as handle:
            status = run_command(
                cmd,
                cwd=REPO_ROOT,
                env=snapshot.environment(),
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
        exit_code: int | None = None if status == 124 else status
        note = (
            f"exceeded per-suite timeout of {args.timeout}s; reaped owned descendants"
            if exit_code is None
            else ""
        )
        wall = time.monotonic() - started

        output = log_path.read_text(encoding="utf-8", errors="replace")
        summaries = TEST_RESULT_RE.findall(output)
        if summaries:
            passed, failed, ignored, measured, filtered, secs = summaries[-1]
            result = SuiteResult(
                suite=suite,
                # A summary line followed by a hang still reports TIMEOUT —
                # the fail direction is identical and the report stays honest
                # about which suites wedge.
                verdict=PASS
                if exit_code == 0
                else (TIMEOUT if exit_code is None else FAIL),
                passed=int(passed),
                failed=int(failed),
                ignored=int(ignored),
                measured=int(measured),
                filtered_out=int(filtered),
                # A wedged suite's summary seconds predate the hang; the wall
                # time is the truthful duration for a TIMEOUT row.
                seconds=wall if exit_code is None else (float(secs) if secs else wall),
                exit_code=exit_code,
                note=note,
            )
            executed = result.passed + result.failed + result.measured
            if executed == 0:
                members = (
                    select_tests(listing, [suite])
                    if suite not in {"e2e", "dry_run"}
                    else []
                )
                if (
                    exit_code == 0
                    and result.ignored == len(members)
                    and is_serial_owned(suite, members)
                ):
                    result.verdict = SERIAL_OWNED
                    result.serial_tests = members
                    result.note = (
                        "compiled, not executed here; every member is owned by "
                        "the hard make test-native-unit-timing-serial gate"
                    )
                else:
                    # Zero executions must never become a PASS.
                    result.verdict = VACUOUS
                    vacuous_note = "suite executed 0 tests (all ignored, feature-gated off or compiled out)"
                    # Retain an earlier timeout rather than masking the wedge.
                    result.note = (
                        f"{result.note}; {vacuous_note}"
                        if result.note
                        else vacuous_note
                    )
        else:
            result = SuiteResult(
                suite=suite,
                verdict=TIMEOUT if exit_code is None else ERROR,
                seconds=wall,
                exit_code=exit_code,
                note=note
                or f"no libtest summary line; exit={exit_code}; see logs/{suite}.log",
            )
        results[suite] = result
        # Persist after every suite: a wedged run killed by the job cap still
        # leaves structured partial evidence for the artifact upload.
        _write_results(results_dir, results)
        print(
            f"    {result.verdict.upper()}: {result.passed} passed, {result.failed} failed, "
            f"{result.ignored} ignored ({result.seconds:.1f}s) {result.note}",
            flush=True,
        )
        if status in (130, 143):
            return status  # cancellation does not launch another suite

    return 0  # the gate owns the verdict


def _write_results(results_dir: Path, results: dict[str, SuiteResult]) -> None:
    payload = {name: asdict(result) for name, result in sorted(results.items())}
    (results_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _select_pending(
    suites: list[str], results: dict[str, SuiteResult], batch: int | None
) -> list[str]:
    """Suites without a recorded result yet, in enumeration order, capped at
    `batch` (None = no cap)."""
    pending = [suite for suite in suites if suite not in results]
    return pending if batch is None else pending[:batch]


def _load_results_payload(path: Path) -> dict[str, SuiteResult]:
    """Parse a results.json, rejecting truncated or non-object payloads."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        # Valid JSON whose top level is not an object (a list, null, a
        # scalar) cannot carry per-suite payloads — the same failure
        # class as a truncated write, not a traceback.
        raise TypeError(f"top level must be an object, got {type(raw).__name__}")
    return {name: SuiteResult(**payload) for name, payload in raw.items()}


def cmd_merge(args: argparse.Namespace) -> int:
    """Union per-shard results directories for the single full-sweep gate.

    Every consistency failure still writes the partial union first: the
    downstream gate (never ``--allow-incomplete``) then reports exactly
    which enumerated suites have no result, instead of the lane dying on the
    first shard problem with no evidence.
    """
    suites, _helpers = enumerate_suites()
    known = set(suites)
    merged: dict[str, SuiteResult] = {}
    problems: list[str] = []
    for shard_dir in args.inputs:
        results_path = shard_dir / "results.json"
        if not results_path.is_file():
            problems.append(
                f"{shard_dir}: no results.json — the shard failed before writing results"
            )
            continue
        try:
            shard_results = _load_results_payload(results_path)
        except (json.JSONDecodeError, TypeError) as exc:
            problems.append(f"{results_path} is corrupt: {exc}")
            continue
        for name, result in shard_results.items():
            if name not in known:
                problems.append(
                    f"{results_path}: result for suite `{name}`, which is not in "
                    "the enumeration (stale or foreign artifact?)"
                )
            elif name in merged:
                problems.append(
                    f"{results_path}: suite `{name}` already has a result from an "
                    "earlier shard (double-covered — shard assignment overlap?)"
                )
            else:
                merged[name] = result
    args.results_dir.mkdir(parents=True, exist_ok=True)
    _write_results(args.results_dir, merged)
    print(
        f"merge: {len(merged)} suites from {len(args.inputs)} shard(s); "
        f"the enumeration has {len(suites)}",
        file=sys.stderr,
    )
    if problems:
        for problem in problems:
            print(f"merge: {problem}", file=sys.stderr)
        return 1
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    suites, _helpers = enumerate_suites()
    results_path = args.results_dir / "results.json"
    if not results_path.is_file():
        # The Makefile chains run -> gate; a crashed run (disk full, OOM)
        # must surface as "the run step failed", not a raw traceback.
        print(
            f"gate: {results_path} does not exist — "
            "the `run` step failed before writing results",
            file=sys.stderr,
        )
        return 1
    try:
        results = _load_results_payload(results_path)
    except (json.JSONDecodeError, TypeError) as exc:
        # A truncated write (kill mid-write_text) or a hand-edited payload is
        # the same failure class as a missing file: the run step's output is
        # unusable, so say that instead of tracebacking.
        print(f"gate: {results_path} is corrupt: {exc}", file=sys.stderr)
        return 1

    problems: list[str] = []
    rows: list[tuple[str, str, SuiteResult]] = []  # (suite, gate state, result)

    missing_results = sorted(set(suites) - set(results))
    # Scoped secondary passes (the nightly lane's declaration-retention
    # fixture pass) run a --only subset BY DESIGN; their gate
    # opts out of this check with --allow-incomplete. Every other check below
    # still applies to the suites that ran, and the primary full-sweep lane
    # never passes the flag.
    if not args.allow_incomplete:
        for name in missing_results:
            problems.append(
                f"suite `{name}` was enumerated but has no result (incomplete run)"
            )

    failed = vacuous = passed = serial_owned = 0
    for suite in suites:
        result = results.get(suite)
        if result is None:
            continue
        executed = result.passed + result.failed + result.measured
        if result.verdict == SERIAL_OWNED:
            if (
                result.exit_code == 0
                and executed == 0
                and isinstance(result.serial_tests, list)
                and result.ignored == len(result.serial_tests)
                and is_serial_owned(suite, result.serial_tests)
            ):
                state = "SERIAL-OWNED"
                serial_owned += 1
            else:
                state = "INVALID-SERIAL-OWNER"
                failed += 1
                problems.append(
                    f"suite `{suite}` has no complete compiled hard serial ownership proof"
                )
        elif result.verdict == VACUOUS or (result.verdict == PASS and executed == 0):
            # Vacuity is checked at both layers: `run` records vacuous, and `gate`
            # re-derives it from the counts so a hand-edited or stale
            # results.json cannot launder a 0-test suite into a pass.
            state = "VACUOUS"
            vacuous += 1
            problems.append(
                f"suite `{suite}` executed 0 tests — enable its feature or fix its gating"
            )
        elif result.verdict == PASS:
            state = "PASS"
            passed += 1
        else:
            # There is no known-failures manifest: a red suite is a failing
            # gate, full stop. Fix the suite.
            state = "FAIL"
            failed += 1
            problems.append(f"suite `{suite}` {result.verdict} — failing suite")
        rows.append((suite, state, result))

    lines = [
        "# aiperf integration suites — nightly gate report",
        "",
        f"suites: {len(suites)} | pass: {passed} | fail: {failed} | "
        f"vacuous: {vacuous} | "
        f"serial-owned (not executed here): {serial_owned}",
        "",
        *[f"- {note}" for note in exclusion_notes()],
        "",
        "| suite | state | passed | failed | ignored | time | note |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for suite, state, result in rows:
        note = result.note.replace("|", "\\|")
        lines.append(
            f"| `{suite}` | {state} | {result.passed} | {result.failed} | "
            f"{result.ignored} | {result.seconds:.1f}s | {note} |"
        )
    if problems:
        lines += ["", "## Gate failures", ""]
        lines += [f"- {problem}" for problem in problems]
    report = "\n".join(lines) + "\n"

    report_path = args.results_dir / "report.md"
    report_path.write_text(report, encoding="utf-8")
    sys.stdout.write(report)

    if problems:
        print(f"\ngate: FAIL ({len(problems)} gate failure(s))", file=sys.stderr)
        return 1
    print("\ngate: PASS", file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("enumerate", help="list suite target names (one per line)")

    shards = sub.add_parser(
        "shards", help="print the deterministic shard matrix as single-line JSON"
    )
    shards.add_argument(
        "--count",
        type=int,
        default=4,
        help="total shards (default: 4)",
    )
    shards.add_argument(
        "--batch-size",
        type=int,
        default=3,
        help="suites per upload batch (the workflow's per-shard batch "
        "steps read the emitted per-shard `batches` count)",
    )
    shards.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="fail when a shard needs more batches than this — the CI lane "
        "passes its own static batch-step count so an over-capacity "
        "enumeration fails at plan time instead of leaving suites unrun",
    )

    merge = sub.add_parser(
        "merge", help="union per-shard results.json for the single gate"
    )
    merge.add_argument(
        "inputs",
        type=Path,
        nargs="+",
        help="per-shard results directories (each holding a results.json)",
    )
    merge.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="output directory for the merged results.json",
    )

    run = sub.add_parser("run", help="build and run every suite, writing results.json")
    run.add_argument(
        "--profile", choices=["debug", "release", "release_fat_lto"], default="debug"
    )
    run.add_argument(
        "--features",
        default="full,test-util,bench-support",
        help="cargo feature set ('' for default)",
    )
    run.add_argument(
        "--threads", type=int, default=4, help="libtest --test-threads per suite"
    )
    run.add_argument(
        "--timeout", type=int, default=3600, help="per-suite timeout in seconds"
    )
    run.add_argument(
        "--only",
        default="",
        help="comma-separated suite subset (nightly fixture pass, debugging)",
    )
    run.add_argument(
        "--batch",
        type=int,
        default=None,
        metavar="N",
        help="run at most N suites not yet recorded in results.json, then stop "
        "(the sharded nightly uploads after each batch step, so a "
        "forced runner kill retains every completed batch). The resumed "
        "results.json is SAME-RUN scratch reuse only — results directories "
        "must be fresh for every run/revision, never restored from a "
        "previous run's cache or artifacts",
    )
    run.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="output directory for results.json, report.md, build.log, logs/",
    )

    gate = sub.add_parser(
        "gate",
        help="verify results.json: every enumerated suite ran and passed",
    )
    gate.add_argument("--results-dir", type=Path, required=True)
    gate.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="skip the incomplete-run check; intended for scoped secondary "
        "lanes (the fixture pass) — the primary full-sweep lane must not use it",
    )

    args = parser.parse_args()
    if args.command == "enumerate":
        return cmd_enumerate(args)
    if args.command == "shards":
        return cmd_shards(args)
    if args.command == "merge":
        return cmd_merge(args)
    if args.command == "run":
        return cmd_run(args)
    return cmd_gate(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FreshnessError as error:
        print(f"BUILD_INPUT_REFUSED: {error}", file=sys.stderr, flush=True)
        raise SystemExit(2) from None
