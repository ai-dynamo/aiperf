---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: SWE-bench Verified
---

# SWE-bench Verified

[SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) is 500 real GitHub issues from 12 Python projects, each with tests that the fix must make pass. `--accuracy-benchmark swebench_verified` runs it **single-turn with oracle retrieval**, the setting from the [SWE-bench paper](https://arxiv.org/abs/2310.06770):

- The prompt is the `text` column of [`princeton-nlp/SWE-bench_oracle`](https://huggingface.co/datasets/princeton-nlp/SWE-bench_oracle): the issue, the full contents of the files that the reference fix edits, and an instruction to answer with one patch for `git apply`.
- The `swebench_patch` grader applies the model's patch inside the instance's SWE-bench Docker image and runs the instance's tests, the same way as the official harness (`swebench` 4.1.0).

This is not an agent run: the model gets one request, cannot explore the repository, and is told which files to change. Scores are therefore not comparable with agentic SWE-bench leaderboards.

> [!WARNING]
> The grader **runs code written by the model** inside Docker containers on the machine that runs AIPerf's record processor. Each container has no network, a memory and process limit, and is removed after the run, on timeout, or as soon as the record processor exits. Anyone who can use the Docker daemon is effectively root on that machine, so run untrusted models on a dedicated host. The containers run on whichever daemon the `docker` CLI of the record processor points at (`docker context show`, `DOCKER_HOST`), so check that endpoint and dedicate that daemon's host as well.

## Set up

1. Install AIPerf with the extra, which adds the `swebench` package, in a virtual environment, and keep it active for the commands below:

   ```bash
   uv venv --python 3.12 && source .venv/bin/activate
   uv pip install 'aiperf[swebench]'
   ```

2. Make sure `docker` works for the user that runs AIPerf, on a Linux or macOS host (native Windows is not supported). The images are `linux/amd64` only, so the daemon must run amd64 images: a native x86-64 host, or amd64 emulation (QEMU/binfmt, or Docker Desktop on Apple silicon). Containers are limited in memory and processes but not in disk writes, so keep the storage that holds their writable layers on a filesystem separate from AIPerf's artifacts: Docker's `data-root` for the classic storage drivers, or containerd's root (usually `/var/lib/containerd`) when Docker uses the containerd image store. A test run that fills that disk then cannot take the results with it.

3. Pull the images before the benchmark. The grader runs containers with `--pull never`, and an instance whose image is missing is reported as a grader error instead of stalling the run. Set `REPOS` to the `--accuracy-tasks` you will run (it defaults to the Django example below), or export it empty (`export REPOS=`) to pull all 500:

   ```bash
   REPOS="${REPOS-django/django}" python - <<'EOF' | xargs -P 4 -n 1 docker pull -q --platform linux/amd64
   import os
   from datasets import load_dataset
   template = os.environ.get(
       "AIPERF_ACCURACY_SWEBENCH_IMAGE_TEMPLATE", "swebench/sweb.eval.{arch}.{id}:latest"
   )
   repos = set(filter(None, os.environ.get("REPOS", "").split(",")))
   for row in load_dataset("princeton-nlp/SWE-bench_Verified", split="test"):
       if not repos or row["repo"] in repos:
           print(template.format(arch="x86_64", id=row["instance_id"].replace("__", "_1776_")))
   EOF
   ```

   The images share most of their layers: 99 of them took 31 GB of disk in our test. Docker Hub limits pulls per 6 hours to 100 for anonymous users and 200 for free (Personal) accounts; paid plans are unlimited. Even the 225 Django images exceed one free window, so use a paid account, several pull windows (rerun the command; already pulled images are skipped quickly), or a mirror in your own registry with `AIPERF_ACCURACY_SWEBENCH_IMAGE_TEMPLATE` set to it (the command above then pulls from the mirror). An image that is not pulled makes its instances grader errors, so check that every pull succeeded before the run.

## Run

The command expects an OpenAI-compatible chat server already serving the model at `--url`, with a context window of about 68k tokens (see below); point `--model` and `--url` at your own endpoint.

```bash
aiperf profile \
    --model Qwen/Qwen3-Coder-30B-A3B-Instruct \
    --url localhost:8000 \
    --endpoint-type chat \
    --accuracy-benchmark swebench_verified \
    --accuracy-tasks django/django \
    --request-count 225 \
    --concurrency 8 \
    --extra-inputs '{"temperature": 0}'
```

Tasks are repositories (`astropy/astropy`, `django/django`, `sympy/sympy`, ...); without `--accuracy-tasks` all 500 instances are loaded, minus those whose prompt is longer than `AIPERF_ACCURACY_SWEBENCH_MAX_PROMPT_CHARS`. The default of 150,000 characters keeps 465 instances, 464 after the default exclusion; the longest is about 50,000 Qwen3 tokens. `max_tokens` is 16384, so the server needs a context window of about 68k tokens. To keep every instance, set the variable to `0` and `AIPERF_ACCURACY_SWEBENCH_EXCLUDE` to an empty string; the longest prompt is then about 115,000 Qwen3 tokens, so with the generation budget the server needs about 131k tokens of context (check the count with your model's tokenizer).

Set `--request-count` to the number of loaded instances: without it, AIPerf sends `max(10, 2 × concurrency)` requests and grades only those. Accuracy runs use `sequential` dataset sampling (the only order accuracy mode accepts), so that is one request per instance. The loader logs the count for the selected tasks (`swebench_verified: kept N instances`). With the defaults, `django/django` has 225 and the full set 464.

In our test, one container (patch, test run, and teardown) took 5.4 seconds at the median and 78 seconds at most, so grading all instances with the default 8 concurrent containers takes on the order of 10 minutes, overlapping with generation.

## Read the results

The grader writes one of these labels to the `actual` field of each record in `accuracy_export.jsonl`. Only `pass` is correct.

| Label | Meaning |
|---|---|
| `pass` | Every `FAIL_TO_PASS` and `PASS_TO_PASS` test succeeded by the harness's rules (`PASSED`, or `XFAIL` for an expected failure) |
| `fail` | A listed test failed, errored, or did not run, and none was skipped |
| `evasion` | At least one listed test was skipped (from the test log, or from a JUnit report pytest writes alongside it, since plain `pytest -rA` does not name skipped tests) |
| `test_tampered` | The patch (in full, or the hunks a failed `git apply --reject` left applied) changed a test file (anything under a `tests` directory, `test_*.py`, `*_test.py` or `*_tests.py`, the test patch's files), a `conftest.py`, `pytest.ini`, `.pytest.ini` or `tox.ini`, or the pytest settings in `setup.cfg` or `pyproject.toml`. The edited files are those the diff names plus every file whose content the patch changed in the container. The `explanation` field has the test outcome |
| `patch_failed` | `git apply`, `git apply --reject` and `patch --fuzz=5` all failed (also flagged `unparsed`) |
| `no_patch` | The response has no diff (also flagged `unparsed`) |
| `timeout` | The container ran longer than `AIPERF_ACCURACY_SWEBENCH_TIMEOUT` and was killed before the patch was rejected or the tests finished. A run killed after the whole script finished is labeled from its log, as if it had exited in time; one killed in between (tests done, JUnit report not yet printed) is a grader error, as is one killed after the patch step began but before the list of changed files was printed, unless a test edit is already confirmed |

A missing image, a Docker error, a container that exited before the patch step or the test run finished (for example the container ran out of memory), test output over 64 MiB (the truncated log cannot show which tests ran), or a malformed instance is a grader error instead: the record has `grader_error: true`, an empty `actual`, and the cause in `explanation`. The exception is a run whose test edit is already confirmed: it stays `test_tampered` (`grader_error: false`) even when its tests cannot be scored. It counts as not passed but stays in `total`. When the run has grader errors, `correct / (total - grader_errors)` from `accuracy_results.csv` is the rate over graded instances only, not the benchmark resolve rate; if `total - grader_errors` is 0, no rate can be computed.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `AIPERF_ACCURACY_SWEBENCH_VERIFIED_REVISION` | `c104f840…` | Pinned SWE-bench Verified revision |
| `AIPERF_ACCURACY_SWEBENCH_ORACLE_REVISION` | `d335ae21…` | Pinned SWE-bench_oracle revision |
| `AIPERF_ACCURACY_SWEBENCH_EXCLUDE` | see below | Instance ids to drop, as a comma-separated list or JSON array; an empty string disables this list (the prompt cap still applies) |
| `AIPERF_ACCURACY_SWEBENCH_MAX_PROMPT_CHARS` | `150000` | Drop instances with a longer prompt; `0` disables the cap (the exclusion list still applies) |
| `AIPERF_ACCURACY_SWEBENCH_IMAGE_TEMPLATE` | `swebench/sweb.eval.{arch}.{id}:latest` | Image per instance; `{id}` has `__` replaced by `_1776_` |
| `AIPERF_ACCURACY_SWEBENCH_TIMEOUT` | `120` | Seconds per container |
| `AIPERF_ACCURACY_SWEBENCH_CONCURRENCY` | `8` | Concurrent containers per record processor |
| `AIPERF_ACCURACY_SWEBENCH_MEMORY_MB` | `4096` | Memory limit per container |
| `AIPERF_ACCURACY_SWEBENCH_PIDS_LIMIT` | `1024` | Process limit per container |

The default exclusions are instances whose reference fix does not pass in the harness:

| Instance | Reason |
|---|---|
| `astropy__astropy-7606` | `PASS_TO_PASS` lists `test_compose_roundtrip[]`, which the test run in the image never reports, so it counts as failed |

## Differences from the official harness

- The patch is extracted with the harness's `extract_diff` (from `swebench.inference`, so `<patch>` tags, ```` ```diff ```` fences and bare diffs are handled exactly as there), but a response with no diff is labeled `no_patch` without starting a container.
- `evasion`: the harness leaves skipped tests out of both the pass and the fail count, so it scores a patch that only skips the failing tests as resolved. AIPerf does not.
  Skips are read from the harness's log parser and, for pytest repositories, from a JUnit report. Runners whose log parser does not record skips and that do not run pytest (SymPy's `bin/test`) report a skipped listed test as missing, which is `fail`, not `evasion`.
- `test_tampered`: the harness restores the files that the test patch touches before running the tests, so editing them has no effect there, but a new `conftest.py` does. AIPerf scores any such edit as not correct.
- Containers run with `--network none`. All instances whose reference fix passed in our test did so without network access.
- The grader reads the test results, the change report and the JUnit report from the container the patch runs in. Like the official harness, which parses test output the patched code can write, it does not defend against a patch written to rewrite that output or the grader's files in the container.
