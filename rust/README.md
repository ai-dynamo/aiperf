<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AIPerf: native Rust build (experimental)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Discord](https://dcbadge.limes.pink/api/server/D92uqZRjCZ?style=flat)](https://discord.gg/D92uqZRjCZ)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/ai-dynamo/aiperf)

> [!WARNING]
> **A note about the Rust version of AIPerf**
>
> The Rust version is experimental and still under active development. Until it is ready, the [Python version](https://github.com/ai-dynamo/aiperf/tree/v0.15.0#basic-usage) remains our stable release.
>
> - The Rust CLI is close to the Python CLI, but bugs or missing features can make it behave differently.
> - Bugs can affect reported results.
>
> **For the highest-sensitivity benchmarks, we recommend confirming results with the Python CLI until the Rust version's initial release.** We expect pre-release binaries to be available in January 2027, with the initial release around the end of March 2027.

This is the native Rust build of AIPerf, a benchmarking tool
that measures the performance of generative AI models served by an inference
solution. It installs an `aiperf` command whose CLI follows the
[Python version](https://github.com/ai-dynamo/aiperf#readme): `aiperf profile`
runs the benchmark natively, and the `aiperf analyze` and `aiperf plot`
utilities run on the Python package installed alongside it.

## Installation

> [!IMPORTANT]
> Install the native build into its **own virtual environment**. The Python
> version and the native build both install a package named `aiperf` that
> provides the `aiperf` command, so installing one into an environment
> replaces the other. `pip install aiperf` installs the Python version.

Prebuilt wheels of the native build are not published yet. Until they are,
build it from source with one of the methods below.

### Prerequisites

- Python 3.11, 3.12 or 3.13, Git, and network access to fetch Rust crates.
- A Rust toolchain installed with [rustup](https://rustup.rs). The build pins
  Rust 1.100.0 in
  [`rust-toolchain.toml`](https://github.com/ai-dynamo/aiperf/blob/main/rust/rust-toolchain.toml),
  and rustup installs that version automatically on the first build.
- A C compiler (on Windows, the Visual Studio C++ build tools).
- On Linux:
  - `clang` and a fast linker, `mold` on x86_64 or `lld` on aarch64, which the
    build selects in
    [`.cargo/config.toml`](https://github.com/ai-dynamo/aiperf/blob/main/rust/.cargo/config.toml);
  - the static C runtime: `libc6-dev` on Debian or Ubuntu (part of
    `build-essential`), `glibc-static` on RHEL-family systems.

  On Debian or Ubuntu:

  ```bash
  sudo apt install build-essential clang mold   # aarch64: clang lld
  ```

- On macOS, the Linux musl standard library for the Mac's own architecture:

  ```bash
  # Apple silicon
  rustup toolchain install 1.100.0 --target aarch64-unknown-linux-musl
  # Intel
  rustup toolchain install 1.100.0 --target x86_64-unknown-linux-musl
  ```

The first build compiles the whole workspace in release mode: about an hour of
CPU time and about 5 GB of disk space for build output.

### Install from source with pip

```bash
python3 -m venv .venv-native
source .venv-native/bin/activate
pip install "git+https://github.com/ai-dynamo/aiperf.git#subdirectory=rust"
```

### Install from source with uv

```bash
uv venv --python 3.12 .venv-native
source .venv-native/bin/activate
uv pip install "git+https://github.com/ai-dynamo/aiperf.git#subdirectory=rust"
```

### Build a wheel

To build a wheel you can install on other machines with the same operating
system and CPU architecture, build it with [maturin](https://www.maturin.rs)
from a checkout:

```bash
git clone https://github.com/ai-dynamo/aiperf.git
cd aiperf/rust
python3 -m venv .venv-native
source .venv-native/bin/activate
pip install "maturin>=1.13,<2"
maturin build
pip install target/wheels/aiperf-*.whl
```

`maturin build` writes the wheel to `target/wheels/`.

## Quick start

Check the installation, with the virtual environment activated:

```bash
aiperf --version
aiperf --help
aiperf profile --help
```

`aiperf --version` prints the package version followed by the source revision
it was built from when built from a git checkout, for example
`0.16.0-dev.0 (1a2b3c4d5e)`. A build from a source archive prints only the
package version.

Profile an OpenAI-compatible chat endpoint. This example assumes a server
listening on `localhost:8000` and serving `Qwen/Qwen3-0.6B`; replace the URL
and model with your own. Without a server, `make -C rust install-mock` installs
`aiperf-mock-server` to `~/.cargo/bin`; it listens on port 8000 by default.

```bash
aiperf profile \
  --model Qwen/Qwen3-0.6B \
  --url http://localhost:8000 \
  --endpoint-type chat \
  --streaming \
  --concurrency 4 \
  --request-count 20
```

By default the tokenizer for `--model` is downloaded from Hugging Face; use
`--tokenizer` to choose a different one. At the end of the run AIPerf prints
tables of latency and throughput metrics and writes its results to a run
directory under `artifacts/`, here
`artifacts/Qwen_Qwen3-0.6B-openai-chat-concurrency4/`. It contains
`profile_export_aiperf.json` and `profile_export_aiperf.csv` (summary
metrics), `profile_export.jsonl` (per-request records) and `logs/aiperf.log`.

### Analyze and plot results

`aiperf analyze` and `aiperf plot` run on the Python package installed with the
native build. They use `$AIPERF_PYTHON` if it is set, otherwise the Python
interpreter installed alongside `aiperf`, then the `python` found on `PATH`.
Run them with the virtual environment activated, or set `AIPERF_PYTHON` to that
environment's interpreter. For example, to draw a per-session timeline of a run:

```bash
aiperf analyze swim-lane artifacts/Qwen_Qwen3-0.6B-openai-chat-concurrency4/
```

`aiperf plot <run directory>` renders PNG charts through Kaleido, which needs a
working Google Chrome installation.

## Documentation

- `aiperf --help` and `aiperf <command> --help` describe every command and
  option of the native build.
- The [AIPerf documentation](https://github.com/ai-dynamo/aiperf/tree/main/docs)
  covers concepts, tutorials and metrics. It is written for the Python version;
  the native CLI is close to it, but option details can differ, so check
  `--help` when in doubt.

## Reporting issues

Report bugs and missing features in
[GitHub issues](https://github.com/ai-dynamo/aiperf/issues). Say that you are
using the native Rust build and include the output of `aiperf --version`, the
full command line, and the error output.

## License

AIPerf is licensed under the
[Apache License 2.0](https://github.com/ai-dynamo/aiperf/blob/main/rust/LICENSE).

Third-party notices for bundled assets are in
[ATTRIBUTIONS.md](https://github.com/ai-dynamo/aiperf/blob/main/rust/ATTRIBUTIONS.md).
The runtime container also bundles FFmpeg (LGPL v2.1+) and its codec libraries;
see [ATTRIBUTIONS-container.md](https://github.com/ai-dynamo/aiperf/blob/main/rust/ATTRIBUTIONS-container.md).
