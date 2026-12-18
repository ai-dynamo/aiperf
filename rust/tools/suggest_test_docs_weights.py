#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Suggest test-docs-end-to-end ``weight=`` updates from observed nightly runtimes.

The matrix sharder in ``tests/ci/test_docs_end_to_end/main.py`` uses LPT
bin-packing keyed on each tutorial command's ``weight=`` annotation. Weights
are author-supplied guesses and drift as the tutorial set evolves. This script
reads the actual per-command runtimes from a finished Nightly workflow run,
matches each log entry back to the markdown bash block that produced it, and
prints a markdown table of suggested ``weight=`` updates.

Purely informational — nothing is mutated. Designed to be run as a
non-blocking CI step that writes to ``$GITHUB_STEP_SUMMARY``, or locally
against any prior run via ``--run-id <id>``.

Usage:

    python3 tools/suggest_test_docs_weights.py --run-id 26095921607
    python3 tools/suggest_test_docs_weights.py        # in CI, picks $GITHUB_RUN_ID

Exits 0 even when suggestions are emitted; it's a report, not a gate.

Security posture of the log fetch: the per-shard logs are fetched over
bounded REST (30 s timeout) with the bearer token, repo slug, and API base
resolved once into a single context. ``GITHUB_API_URL`` overrides are honored
only when they are HTTPS on the API host that matches the resolved repo host;
redirects are followed only to HTTPS hosts on an allowlist (the GitHub API
host itself and, for github.com, Azure blob storage), and the Authorization
header is stripped before any redirect hop. Errors are redacted and bounded
before they reach runner-visible logs, the step summary, or the artifact:
signed redirect URLs and response bodies are never included.
"""

from __future__ import annotations

import argparse
import http.client
import json
import logging
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import IO

if __package__:
    from .repo_layout import NATIVE_ROOT, REPO_ROOT
else:
    # Direct and isolated (``python -I``) runs need the script's own directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from repo_layout import NATIVE_ROOT, REPO_ROOT

# Reach the existing parser/data_types so we don't duplicate the bash-block
# extraction logic. Both modules import each other by bare name, so we have
# to extend sys.path rather than importing them as a package. The harness lives
# in the native tree; the tutorials it parses live at the repository root.
sys.path.insert(0, str(NATIVE_ROOT / "tests" / "ci" / "test_docs_end_to_end"))

from data_types import Command  # noqa: E402
from parser import MarkdownParser  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("suggest-weights")

DEFAULT_WEIGHT = Command.__dataclass_fields__["weight"].default
SAFETY_MARGIN = 1.3  # observed × this → suggested
ROUND_TO = 50


@dataclass
class TestRun:
    """One observed test execution from a CI shard log."""

    job_id: int
    job_name: str  # e.g. "vllm-default-openai-1of4"
    test_index: int  # 1-based within the shard
    status: str  # "passed" / "failed" / "exceeded"
    actual_seconds: int
    bash_content: str  # canonicalized for matching
    passed_line_index: int  # 1-based line number in the step log


@dataclass
class Suggestion:
    """One proposed weight change."""

    file_path: str
    start_line: int
    current_weight: int
    observed_seconds: int
    suggested_weight: int
    reason: str  # "default underweight" / "underweight" / "overweighted"
    job_log_url: str | None


# --------------------------------------------------------------------------- #
# Log parsing
# --------------------------------------------------------------------------- #

_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2}):(\d{2}):(\d{2})\.")
_EXEC_BLOCK_RE = re.compile(
    r"Executing AIPerf command (?P<n>\d+)/\d+ against [\w-]+:.*?"
    r"Command:\s*(?P<body>.*?)(?:\n[^\n]*With UI flag|=========)",
    re.DOTALL,
)


def _ts_seconds(line: str) -> int | None:
    m = _TS_RE.search(line)
    if not m:
        return None
    return int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4))


def _canonicalize_bash(body: str) -> str:
    """Strip log-prefix timestamps and collapse whitespace for matching."""
    stripped = re.sub(r"^[^\n]*?- INFO - ", "", body, flags=re.M)
    stripped = re.sub(r"^\d{4}-\d{2}-\d{2}T[\d:.]+Z\s+", "", stripped, flags=re.M)
    return re.sub(r"\s+", " ", stripped).strip()


def parse_shard_log(log_text: str, job_id: int, job_name: str) -> list[TestRun]:
    """Extract test-run records from one shard's step log."""
    start_seconds: dict[int, int] = {}
    end_seconds: dict[int, int] = {}
    end_line: dict[int, int] = {}
    status: dict[int, str] = {}

    for line_idx, line in enumerate(log_text.splitlines(), start=1):
        m = re.search(r"Running AIPerf test (\d+)/", line)
        if m:
            ts = _ts_seconds(line)
            if ts is not None:
                start_seconds[int(m.group(1))] = ts
            continue
        m = re.search(r"AIPerf test (\d+) (passed|failed|exceeded)", line)
        if m:
            ts = _ts_seconds(line)
            n = int(m.group(1))
            if ts is not None:
                end_seconds[n] = ts
                end_line[n] = line_idx
                status[n] = m.group(2)

    runs: list[TestRun] = []
    for m in _EXEC_BLOCK_RE.finditer(log_text):
        n = int(m.group("n"))
        body = m.group("body")
        bash = _canonicalize_bash(body)
        s = start_seconds.get(n)
        e = end_seconds.get(n)
        if s is None or e is None:
            continue
        # Handle UTC midnight crossing within a long shard.
        actual = (e - s) % (24 * 3600)
        runs.append(
            TestRun(
                job_id=job_id,
                job_name=job_name,
                test_index=n,
                status=status.get(n, "unknown"),
                actual_seconds=actual,
                bash_content=bash,
                passed_line_index=end_line.get(n, 0),
            )
        )
    return runs


# --------------------------------------------------------------------------- #
# GH API
# --------------------------------------------------------------------------- #


def _gh(*args: str) -> str:
    """Run ``gh`` and return stdout. Errors propagate."""
    out = subprocess.run(["gh", *args], check=True, capture_output=True, text=True)
    return out.stdout


def fetch_test_docs_jobs(run_id: int) -> list[tuple[int, str]]:
    """Return [(job_id, name)] for every test-docs matrix shard in a run."""
    data = json.loads(
        _gh("api", f"/repos/{_repo_slug()}/actions/runs/{run_id}/jobs?per_page=100")
    )
    out = []
    for j in data.get("jobs", []):
        name = j.get("name", "")
        # Matrix-job names: "Test Docs End-to-End / Test Docs End-to-End (vllm-…)"
        if "Test Docs End-to-End / Test Docs End-to-End (" in name:
            shard_label = name.rsplit("(", 1)[-1].rstrip(")")
            out.append((j["id"], shard_label))
    return out


HTTP_TIMEOUT_SECONDS = 30
# Upstream fetches 8 shards concurrently; keep the same bound.
MAX_LOG_FETCH_WORKERS = 8

_GITHUB_COM = "github.com"
_GITHUB_COM_API_HOST = "api.github.com"
# github.com job-log 302s land on pre-signed Azure Blob Storage URLs.
_GITHUB_COM_BLOB_SUFFIXES = (".blob.core.windows.net",)

_REPO_SLUG_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_ERROR_TEXT_LIMIT = 160


def _bounded(text: object, limit: int = _ERROR_TEXT_LIMIT) -> str:
    """Printable-only, length-bounded rendering of untrusted error text.

    Server-controlled reason phrases and redirect locations can carry ANSI
    escapes or GitHub Actions log commands (``::error ::...``); strip
    non-printable characters and truncate before anything reaches CI logs.
    """
    printable = "".join(c for c in str(text) if c.isprintable())
    if len(printable) > limit:
        return f"{printable[:limit]}... [truncated]"
    return printable


def _scrub(text: object, token: str) -> str:
    """Remove the bearer token from untrusted text before it is logged."""
    rendered = str(text)
    if token:
        rendered = rendered.replace(token, "<redacted>")
    return rendered


class UnsafeRedirectError(RuntimeError):
    """A redirect target failed the transport policy (non-HTTPS/untrusted host)."""


class _StripAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Follow the 302 to the log blob, with a host policy and no token leak.

    ``urlopen`` replays the Authorization header on every hop, and the
    pre-signed blob-storage URL holding the log rejects a GitHub token with
    401 — so the header is stripped on every permitted redirect. A redirect
    is permitted only to HTTPS on an explicitly allowed host (exact match or
    allowed suffix); anything else fails closed. Error text carries the host
    only, never the full redirect URL: for blob storage that URL is a signed
    secret.
    """

    def __init__(
        self,
        allowed_hosts: frozenset[str] = frozenset(),
        allowed_suffixes: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        self._allowed_hosts = allowed_hosts
        self._allowed_suffixes = allowed_suffixes

    def _check_target(self, newurl: str) -> None:
        parts = urllib.parse.urlsplit(newurl)
        host = parts.hostname or ""
        if parts.scheme != "https" or not (
            host in self._allowed_hosts or host.endswith(self._allowed_suffixes)
        ):
            raise UnsafeRedirectError(
                f"refusing redirect to non-allowlisted target "
                f"(scheme={parts.scheme or 'none'}, host={host or 'none'})"
            )

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is None:
            return None
        self._check_target(new.full_url)
        # Request stores headers capitalized; match case-insensitively.
        for name in list(new.headers):
            if name.lower() == "authorization":
                new.remove_header(name)
        return new


def _host_from_url(url: str) -> str | None:
    """Host portion of a git remote or server URL, without scheme, user, or port."""
    m = re.match(r"(?:[\w+.-]+://)?(?:[^@/]+@)?([^/:]+)", url.strip())
    return m.group(1).lower() if m else None


def _gh_host() -> str:
    """Host owning the target repo, enterprise-aware, ``github.com`` by default."""
    host = os.environ.get("GH_HOST")
    if host:
        return host.lower()
    # The git-remote fallback spawns a ``git config`` subprocess, so it runs
    # only when the environment does not already name a host.
    server_url = os.environ.get("GITHUB_SERVER_URL")
    if server_url:
        host = _host_from_url(server_url)
        if host:
            return host
    remote_url = _git_remote_url()
    if remote_url:
        host = _host_from_url(remote_url)
        if host:
            return host
    return _GITHUB_COM


def _api_base(host: str) -> str:
    """Resolve the REST API base for ``host``, fail-closed on bad overrides.

    A ``GITHUB_API_URL`` override is honored only when it is HTTPS and its
    host is the expected API host for the resolved repo host
    (``api.github.com`` for github.com, the repo host itself for GHE). An
    HTTP or foreign-host override would receive the bearer token, so it is
    rejected outright.
    """
    expected_api_host = _GITHUB_COM_API_HOST if host == _GITHUB_COM else host
    base = os.environ.get("GITHUB_API_URL")
    if base:
        parts = urllib.parse.urlsplit(base.rstrip("/"))
        if parts.scheme != "https" or (parts.hostname or "") != expected_api_host:
            raise RuntimeError(
                "Rejecting GITHUB_API_URL override: expected "
                f"https://{expected_api_host}[...], got scheme="
                f"{parts.scheme or 'none'} host={parts.hostname or 'none'}"
            )
        return base.rstrip("/")
    return (
        f"https://{_GITHUB_COM_API_HOST}"
        if host == _GITHUB_COM
        else f"https://{host}/api/v3"
    )


def _gh_token(host: str) -> str:
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        return token.strip()
    return _gh("auth", "token", "--hostname", host).strip()


@dataclass(frozen=True)
class GhContext:
    """Per-run constants for the REST log fetch, resolved once before any request.

    Binds the API base, repo slug, and bearer token to one intended identity
    so no shard fetch can silently retarget a different host or repo.
    """

    api_base: str
    repo_slug: str
    token: str
    opener: urllib.request.OpenerDirector


def resolve_gh_context() -> GhContext:
    host = _gh_host()
    api_base = _api_base(host)
    api_host = urllib.parse.urlsplit(api_base).hostname or ""
    # Redirects are allowed to the API host itself (same-host hops) and, for
    # github.com, to Azure blob storage where the signed log URLs live. GHE
    # instances get same-host-only: their object-storage topology is
    # deployment-specific, so a foreign-host hop fails closed.
    suffixes = _GITHUB_COM_BLOB_SUFFIXES if host == _GITHUB_COM else ()
    opener = urllib.request.build_opener(
        _StripAuthOnRedirect(frozenset({host, api_host}), suffixes)
    )
    return GhContext(
        api_base=api_base,
        repo_slug=_repo_slug(),
        token=_gh_token(host),
        opener=opener,
    )


def _decode_log(raw: bytes, job_id: int) -> str:
    text = raw.decode("utf-8", errors="replace")
    if "\ufffd" in text:
        log.warning(
            "Job %d log contained undecodable bytes; substituted U+FFFD. "
            "Test-run counts for this shard may be incomplete.",
            job_id,
        )
    return text


def fetch_job_log(job_id: int, ctx: GhContext) -> str:
    """Fetch one job's raw text log over REST rather than ``gh api``.

    Job logs contain ANSI escape sequences, which gh refuses to emit
    without ``--allow-escape-sequences`` (gh 2.97+); going direct keeps
    this working on whatever gh a contributor has installed.

    Errors are redacted and bounded: the response body (which may echo the
    request) is never read into the message, and ``HTTPError.geturl()`` is
    never used — after a redirect it is the signed blob URL, which is a
    secret. urllib's own redirect scheme-gate raises an ``HTTPError`` whose
    reason embeds the full rejected target URL, so redirect-coded errors
    drop the server reason entirely and name only the request URL's scheme
    and host, matching the ``UnsafeRedirectError`` host-only invariant.
    """
    url = f"{ctx.api_base}/repos/{ctx.repo_slug}/actions/jobs/{job_id}/logs"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {ctx.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with ctx.opener.open(req, timeout=HTTP_TIMEOUT_SECONDS) as resp:
            return _decode_log(resp.read(), job_id)
    except UnsafeRedirectError as e:
        raise RuntimeError(
            f"GET {url} failed for job {job_id}: unsafe redirect "
            f"({_bounded(_scrub(e, ctx.token))})"
        ) from e
    except urllib.error.HTTPError as e:
        # Never read the body or use e.geturl(): both can carry secrets.
        # urllib's redirect scheme-gate raises HTTPError whose reason embeds
        # the full rejected target URL ("... - Redirection to url '<url>' is
        # not allowed"), so for redirect-coded errors the server reason is
        # dropped entirely: as with UnsafeRedirectError, only the request
        # URL's scheme and host are named, never the rejected target.
        code = e.code
        if 300 <= code < 400:
            parts = urllib.parse.urlsplit(url)
            reason = (
                f"redirect from {parts.scheme}://{parts.hostname or 'none'} "
                "rejected by transport policy (target URL redacted)"
            )
        else:
            reason = _bounded(_scrub(e.reason or "", ctx.token))
        e.close()
        raise RuntimeError(
            f"GET {url} failed for job {job_id}: HTTP {code} {reason}"
        ) from e
    except (urllib.error.URLError, TimeoutError, http.client.HTTPException) as e:
        raise RuntimeError(
            f"GET {url} failed for job {job_id}: {_bounded(_scrub(e, ctx.token))}"
        ) from e


def fetch_shard_logs(jobs: list[tuple[int, str]], ctx: GhContext) -> list[str | None]:
    """Fetch every shard log concurrently; failed shards come back as None.

    ``pool.map`` preserves the input order, so ``zip(jobs, logs)`` keeps the
    deterministic job-to-shard association. Each shard is isolated: one
    unreachable shard discards only its own log, never the others.
    """
    if not jobs:
        return []

    def _fetch(job: tuple[int, str]) -> str | None:
        job_id, job_name = job
        log.info("Fetching log for shard %s (job %d)...", job_name, job_id)
        try:
            return fetch_job_log(job_id, ctx)
        except Exception as e:
            # Informational report: one unreachable shard must not discard the
            # rest. The message is already redacted by fetch_job_log, but the
            # scrub+bound is applied again here as defense in depth.
            log.warning(
                "Skipping shard %s (job %d): %s",
                job_name,
                job_id,
                _bounded(_scrub(e, ctx.token)),
            )
            return None

    with ThreadPoolExecutor(max_workers=min(MAX_LOG_FETCH_WORKERS, len(jobs))) as pool:
        return list(pool.map(_fetch, jobs))


@lru_cache(maxsize=1)
def _git_remote_url() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "config", "--get", "remote.origin.url"], text=True
        ).strip()
    except (subprocess.CalledProcessError, OSError):
        return None


@lru_cache(maxsize=1)
def _repo_slug() -> str:
    slug = os.environ.get("GITHUB_REPOSITORY")
    if not slug:
        url = _git_remote_url()
        if url:
            m = re.search(r"[:/]([\w-]+/[\w-]+?)(?:\.git)?$", url)
            if m:
                slug = m.group(1)
    if not slug:
        raise RuntimeError(
            "Cannot determine repo slug; set $GITHUB_REPOSITORY or run inside "
            "a git checkout."
        )
    if not _REPO_SLUG_RE.fullmatch(slug):
        raise RuntimeError(f"Rejecting malformed repo slug: {_bounded(slug, 80)}")
    return slug


# --------------------------------------------------------------------------- #
# Suggestion logic
# --------------------------------------------------------------------------- #


def _round_to(n: int, step: int = ROUND_TO) -> int:
    return max(step, int(round(n / step)) * step)


def derive_suggestions(
    commands: list[Command],
    runs: list[TestRun],
    *,
    threshold: float,
    default_threshold: int,
    run_url: str,
) -> tuple[list[Suggestion], int, int]:
    """Match TestRuns to Commands, compute suggestions.

    Returns (suggestions, matched_count, unmatched_count).
    """
    # Multiple markdown blocks can canonicalize to the same bash content
    # (e.g. a tutorial example duplicated across two pages). Track every
    # Command per key so a single log entry maps to all matching blocks
    # instead of silently dropping all but one.
    by_bash: dict[str, list[Command]] = defaultdict(list)
    for c in commands:
        by_bash[_canonicalize_bash(c.command)].append(c)
    for cmds in by_bash.values():
        if len(cmds) > 1:
            log.info(
                "Bash content shared by %d markdown blocks (suggestions will list each): %s",
                len(cmds),
                ", ".join(f"{c.file_path}:{c.start_line}" for c in cmds),
            )

    matched = 0
    unmatched = 0
    suggestions: list[Suggestion] = []
    for r in runs:
        cmds = by_bash.get(r.bash_content, [])
        if not cmds:
            unmatched += 1
            log.debug("No markdown match for test %d in %s", r.test_index, r.job_name)
            continue
        matched += 1
        if r.status == "failed":
            # A 1-second-fail test gives us no useful timing; skip.
            continue

        # When several markdown blocks share canonicalized bash, the run's
        # runtime applies to all of them — they need the same weight, so
        # emit one Suggestion per Command pointing at each markdown location.
        for cmd in cmds:
            current = cmd.weight
            observed = r.actual_seconds
            suggested = _round_to(int(observed * SAFETY_MARGIN))

            is_default = current == DEFAULT_WEIGHT
            ratio = observed / max(current, 1)
            reason: str | None = None
            if is_default and observed >= default_threshold:
                reason = "default underweight"
            elif ratio > threshold and abs(observed - current) > 60:
                reason = "underweight"
            elif current > 100 and observed * 2 < current:
                reason = "overweighted"

            if reason is None:
                continue

            anchor = (
                f"{run_url}/job/{r.job_id}#step:3:{r.passed_line_index}"
                if r.passed_line_index
                else None
            )
            suggestions.append(
                Suggestion(
                    file_path=str(Path(cmd.file_path).resolve().relative_to(REPO_ROOT)),
                    start_line=cmd.start_line,
                    current_weight=current,
                    observed_seconds=observed,
                    suggested_weight=suggested,
                    reason=reason,
                    job_log_url=anchor,
                )
            )

    return suggestions, matched, unmatched


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #


def render_markdown(
    suggestions: list[Suggestion],
    *,
    run_id: int,
    run_url: str,
    total_matched: int,
    total_unmatched: int,
) -> str:
    lines = [
        f"## Suggested `weight=` changes from run [#{run_id}]({run_url})",
        "",
    ]
    if not suggestions:
        lines.append(
            f"_All {total_matched} matched commands are within ±50 % of "
            f"their declared weight. No suggestions._"
        )
        if total_unmatched:
            lines.append(
                f"\n_({total_unmatched} log entries had no markdown match — "
                f"likely tutorials that changed between the run and HEAD.)_"
            )
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| Tutorial | Line | Current | Observed | Suggested | Reason | Job |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for s in sorted(suggestions, key=lambda x: (-x.observed_seconds, x.file_path)):
        cur = (
            "_default_" if s.current_weight == DEFAULT_WEIGHT else str(s.current_weight)
        )
        link = f"[log]({s.job_log_url})" if s.job_log_url else "—"
        lines.append(
            f"| `{s.file_path}` | {s.start_line} | {cur} | "
            f"{s.observed_seconds} s | **{s.suggested_weight}** | "
            f"{s.reason} | {link} |"
        )
    lines.append("")
    lines.append(
        f"_{len(suggestions)} of {total_matched} matched commands "
        f"recommended for re-weighting "
        f"({total_unmatched} log entries had no markdown match)._"
    )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id",
        type=int,
        default=int(os.environ.get("GITHUB_RUN_ID", 0)) or None,
        help="GitHub Actions run ID to analyze. Defaults to $GITHUB_RUN_ID when set.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=1.5,
        help="Flag a test when observed/declared exceeds this ratio (default 1.5).",
    )
    parser.add_argument(
        "--default-threshold",
        type=int,
        default=120,
        help="Also flag any default-weighted test whose observed runtime exceeds "
        "this many seconds (default 120).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.environ.get("GITHUB_STEP_SUMMARY") or "-",
        help='Write the markdown report here. "-" or omitted prints to stdout.',
    )
    args = parser.parse_args(argv)

    if args.run_id is None:
        parser.error("--run-id is required (or set $GITHUB_RUN_ID).")

    log.info("Enumerating tutorial commands...")
    servers = MarkdownParser().parse_directory(str(REPO_ROOT))
    all_commands: list[Command] = []
    for server in servers.values():
        all_commands.extend(server.aiperf_commands)
    log.info(
        "Found %d aiperf-run blocks across %d servers", len(all_commands), len(servers)
    )

    try:
        ctx = resolve_gh_context()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
        log.error("Cannot resolve GitHub identity for log fetch: %s", _bounded(e))
        return 1
    run_url = f"https://github.com/{ctx.repo_slug}/actions/runs/{args.run_id}"

    log.info("Fetching test-docs shard jobs from run %d...", args.run_id)
    jobs = fetch_test_docs_jobs(args.run_id)
    if not jobs:
        log.error("No test-docs-end-to-end matrix shards found in run %d.", args.run_id)
        return 1

    log.info("Fetching logs for %d shards...", len(jobs))
    logs = fetch_shard_logs(jobs, ctx)

    runs: list[TestRun] = []
    for (job_id, job_name), log_text in zip(jobs, logs, strict=True):
        if log_text is None:
            continue
        log.info("Parsing log for shard %s (job %d)...", job_name, job_id)
        runs.extend(parse_shard_log(log_text, job_id=job_id, job_name=job_name))

    log.info("Collected %d test-run records.", len(runs))

    suggestions, matched, unmatched = derive_suggestions(
        all_commands,
        runs,
        threshold=args.threshold,
        default_threshold=args.default_threshold,
        run_url=run_url,
    )

    md = render_markdown(
        suggestions,
        run_id=args.run_id,
        run_url=run_url,
        total_matched=matched,
        total_unmatched=unmatched,
    )

    if args.output == "-":
        print(md)
    else:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "a", encoding="utf-8") as f:
            f.write(md)
        log.info("Wrote suggestion report to %s", args.output)

    return 0


if __name__ == "__main__":
    sys.exit(main())
