# check=skip=UndefinedVar
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
FROM python:3.13-slim-bookworm@sha256:386df64585134ba00b1d5e307acb1e72f33e9e87dbbb00aad9b8f24dbb51db72 AS base

ENV USERNAME=appuser
ENV APP_NAME=aiperf

# Create app user
RUN groupadd -r $USERNAME \
    && useradd -r -g $USERNAME $USERNAME

# Install uv
# Pinned (tag + multi-arch index digest) so the resolver that installs the
# pinned license and SBOM tools is itself reproducible.
COPY --from=ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 /uv /uvx /bin/

# Create virtual environment
RUN mkdir /opt/$APP_NAME \
    && uv venv /opt/$APP_NAME/venv --python 3.13 \
    && chown -R $USERNAME:$USERNAME /opt/$APP_NAME

# Activate virtual environment
ENV VIRTUAL_ENV=/opt/$APP_NAME/venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

#######################################
########## Local Development ##########
#######################################

FROM base AS local-dev

# https://code.visualstudio.com/remote/advancedcontainers/add-nonroot-user
# Will use the default aiperf user, but give sudo access
# Needed so files permissions aren't set to root ownership when writing from inside container

# Don't want username to be editable, just allow changing the uid and gid.
# Username is hardcoded in .devcontainer
ARG USER_UID=1000
ARG USER_GID=1000

RUN apt-get update -y \
    && apt-get install -y sudo gnupg2 gnupg1 \
    && echo "$USERNAME ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME \
    && mkdir -p /home/$USERNAME \
    && chown -R $USERNAME:$USERNAME /home/$USERNAME \
    && chsh -s /bin/bash $USERNAME

# Install some useful tools for local development
RUN apt-get update -y \
    && apt-get install -y tmux vim git curl procps make

USER $USERNAME
ENV HOME=/home/$USERNAME
WORKDIR $HOME

# https://code.visualstudio.com/remote/advancedcontainers/persist-bash-history
RUN SNIPPET="export PROMPT_COMMAND='history -a' && export HISTFILE=$HOME/.commandhistory/.bash_history" \
    && mkdir -p $HOME/.commandhistory \
    && touch $HOME/.commandhistory/.bash_history \
    && echo "$SNIPPET" >> "$HOME/.bashrc"

RUN mkdir -p /home/$USERNAME/.cache/

ENTRYPOINT ["/bin/bash"]

############################################
############ Wheel Builder #################
############################################
FROM base AS wheel-builder

ARG TARGETARCH
WORKDIR /workspace

# Maturin builds the native executable and mixed Python wheel in one operation.
RUN apt-get update -y \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        clang \
        curl \
        git \
        lld \
        mold \
        protobuf-compiler \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain 1.100.0
# .cargo/config.toml pins both Linux targets to `linker = "clang"` (matching
# ai-dynamo's canonical toolchain): x86_64-unknown-linux-gnu links with
# `-fuse-ld=mold` and aarch64-unknown-linux-gnu with `-fuse-ld=lld`. The leg
# needs `clang` plus that architecture's selected backend, or it fails at link
# time ("linker `clang` not found" / "invalid linker name in argument
# '-fuse-ld=...'") before any error surfaces from cargo itself. Both backends
# are installed for one shared package list; each architecture uses only its own.
# Expose protoc explicitly for any proto-compiling build script, matching
# ai-dynamo's builder.
ENV PATH="/root/.cargo/bin:${PATH}" \
    PROTOC=/usr/bin/protoc
RUN uv pip install --python "${VIRTUAL_ENV}/bin/python" "maturin>=1.13,<2"

# Runner feature profile selected at build time:
#   offline (default) — full-fat: the crate's `full` feature set
#                       (`--features full`).
#   online            — HTTP/gRPC and native distributed roles,
#                       including published-reference (`s3://`, `http(s)://`)
#                       dataset acquisition, which the CLI's `default` set
#                       carries, plus the `eval` and `kube` product surfaces
#                       and eval on Kubernetes (`--no-default-features
#                       --features remote-datasets,grpc,distributed,eval,
#                       kube,eval-kubernetes`). Parquet is always built in.
# The container build passes this via --build-arg AIPERF_RUNNER_PROFILE (see
# .github/workflows/nightly.yml); the wheel-artifact extraction uses the default.
ARG AIPERF_RUNNER_PROFILE=offline
# Cargo build profile for the aiperf wheel below. Wheels ship the standard
# `release` profile; override with `dev` (maps to the `debug` target
# subdirectory). `release_fat_lto` is reserved for fully released major
# PyPI versions.
ARG CARGO_BUILD_PROFILE=release
# Cargo parallelism. BuildKit gives build steps a 1024 open-file limit, which rustc and
# linker spawns exceed on high-core hosts ("Too many open files (os error 24)" on a
# 192-core node). Default to min(nproc, 32); override with --build-arg CARGO_BUILD_JOBS=N.
ARG CARGO_BUILD_JOBS

# Copy the frontend sources plus the Rust workspace, which builds the
# `aiperf` binary. The single wheel's pyproject.toml is the repo-root one
# (Maturin backend). src/ is copied to /workspace/src (not flattened) because
# Maturin's `python-source = "src"` resolves against the repo root and packages
# the src-layout frontend.
COPY pyproject.toml uv.lock README.md LICENSE ATTRIBUTIONS.md Cargo.toml Cargo.lock /workspace/
COPY src /workspace/src
COPY contracts /workspace/contracts
# Native Kubernetes encoding embeds this Helm CRD schema at compile time.
COPY deploy/helm/aiperf-operator/templates/crd-aiperfjob.yaml /workspace/deploy/helm/aiperf-operator/templates/crd-aiperfjob.yaml
COPY tools /workspace/tools
# `aiperf` declares this optional fixture as a path dependency. Cargo reads
# every path manifest before feature selection, so preserve its repository-relative
# location even though production wheel builds do not enable the fixture feature.
COPY tests/fixtures/declaration-extension /workspace/tests/fixtures/declaration-extension
# .cargo/config.toml sets the workspace build's `--cfg tokio_unstable`.
COPY .cargo /workspace/.cargo
# The Cargo workspace (manifest + lockfile at repo root; all member crates) lives under crates/.
COPY crates /workspace/crates

# Build the single mixed wheel with Maturin and the native HTTP mock (packaged
# alongside the CLI for reproducible online probes) in ONE RUN. Maturin compiles
# the unified `aiperf` binary (entry point + execution engine) with the runner
# profile's feature selection and packages it with the `src/aiperf` support
# modules. Owned inputs are touched exactly once, before both builds, so cached
# targets cannot trust an older archive's mtimes. A second touch between the
# builds would re-dirty shared workspace inputs unnecessarily. The two builds
# keep their distinct feature graphs, so some recompilation can remain; actual
# reuse and timing require a BuildKit run. `&&` chaining fails the layer if
# either build fails.
RUN --mount=type=cache,id=aiperf-cargo-registry-${TARGETARCH},target=/root/.cargo/registry,sharing=locked \
    --mount=type=cache,id=aiperf-cargo-git-${TARGETARCH},target=/root/.cargo/git,sharing=locked \
    --mount=type=cache,id=aiperf-cargo-target-${TARGETARCH},target=/workspace/target,sharing=locked \
    cd /workspace \
    && find . -path ./target -prune -o -type f -exec touch {} + \
    && export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-$(n=$(nproc); if [ "$n" -gt 32 ]; then echo 32; else echo "$n"; fi)}" \
    && case "${AIPERF_RUNNER_PROFILE}" in \
         offline) CLI_FEATURES="--features full" ;; \
         online)  CLI_FEATURES="--no-default-features --features remote-datasets,grpc,distributed,eval,kube,eval-kubernetes,server-metrics-storage" ;; \
         *) echo "unknown AIPERF_RUNNER_PROFILE='${AIPERF_RUNNER_PROFILE}' (expected 'offline' or 'online')" >&2; exit 1 ;; \
       esac \
    && case "${CARGO_BUILD_PROFILE}" in dev) TARGET_DIR=debug ;; *) TARGET_DIR="${CARGO_BUILD_PROFILE}" ;; esac \
    && maturin build --out /dist --profile ${CARGO_BUILD_PROFILE} ${CLI_FEATURES} \
    && cargo build --locked --profile "${CARGO_BUILD_PROFILE}" -p aiperf-mock-server \
    && mkdir -p /mock-bin \
    && cp "target/${TARGET_DIR}/aiperf-mock-server" /mock-bin/

# Export-only stage: scratch-based so `docker buildx build --target
# wheel-artifact --output type=local,dest=<dir>` writes only the wheel file
# (a few MB) instead of the ~400 MB wheel-builder filesystem.
FROM scratch AS wheel-artifact
COPY --from=wheel-builder /dist/ /

############################################
############# Env Builder ##################
############################################
FROM base AS env-builder

WORKDIR /workspace

# Install build dependencies. No dpkg-installed.txt snapshot is written:
# nothing downstream consumes it, and shipping it alongside runtime-pkgs.txt
# would mislead (build-only packages that never ship).
RUN mkdir -p /opt/licenses/dpkg \
    && apt-get update -y \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        libogg-dev \
        libopus-dev \
        libvorbis-dev \
        libvpx-dev \
        nasm \
        pkg-config \
        yasm \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Build ffmpeg with libvpx (VP9), libvorbis and libopus.
#
# ENABLE_FFMPEG=0 skips the from-source compile entirely. This is the single
# longest step in the image build (dominant under QEMU cross-arch emulation,
# where it can exceed the rest of the build combined), and ffmpeg is only
# needed for synthetic audio/video dataset generation. Builds that will never
# exercise those workloads -- operator/controller images, CI smoke images --
# can skip it. The stage still creates /opt/ffmpeg/{bin,lib} so the runtime
# stage's unconditional `COPY --from=env-builder /opt/ffmpeg` stays valid;
# the directories are simply empty, and aiperf's ffmpeg probe degrades to
# "unavailable" at runtime rather than failing at import.
#
# When it is built, the codec set is deliberately minimal. A default build
# ships hundreds of codecs; AIPerf only encodes VP8/VP9 with Vorbis or Opus, so
# --disable-everything plus the allowlist below keeps the set small, and
# --disable-autodetect stops configure linking stray dev packages. The artifact
# still exceeds the lists: muxers add aac_adtstoasc (not an AAC codec), and
# --enable-ffmpeg adds 18 filters. Verify with `ffmpeg -encoders`, not `-codecs`.
#
# The tarball comes from ffmpeg.org only and is checked against FFMPEG_SHA256,
# so bumping FFMPEG_VERSION requires updating the hash too. curl rather than
# wget: wget treats a failed TLS handshake as fatal and never retries it, and
# ffmpeg.org intermittently stalls handshakes for minutes. --connect-timeout
# covers the handshake, so a stall is cut short and retried. --retry-max-time
# bounds the whole retry window, because a 429/503 Retry-After header overrides
# --retry-delay and could otherwise stall the build for as long as it asks.
# --max-time must stay well under --retry-max-time: curl only retries a failure
# that ends inside the retry window, so a transfer that stalls after connecting
# is retried only if its timeout fires first. 120 s still allows ~100 KB/s for
# the ~12 MB tarball.
ARG FFMPEG_VERSION=8.1.2
ARG FFMPEG_SHA256=464beb5e7bf0c311e68b45ae2f04e9cc2af88851abb4082231742a74d97b524c
ARG ENABLE_FFMPEG=1
RUN if [ "${ENABLE_FFMPEG}" != "1" ]; then \
        echo "ENABLE_FFMPEG=${ENABLE_FFMPEG}: skipping ffmpeg build"; \
        mkdir -p /opt/ffmpeg/bin /opt/ffmpeg/lib /opt/licenses/ffmpeg; \
        exit 0; \
    fi; \
    { curl -fSL --no-progress-meter \
        --retry 5 --retry-all-errors --retry-delay 10 --retry-max-time 300 \
        --connect-timeout 30 --max-time 120 \
        -o ffmpeg-${FFMPEG_VERSION}.tar.xz \
        https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz \
    && echo "${FFMPEG_SHA256}  ffmpeg-${FFMPEG_VERSION}.tar.xz" | sha256sum -c - \
    && tar -xf ffmpeg-${FFMPEG_VERSION}.tar.xz \
    && cd ffmpeg-${FFMPEG_VERSION} \
    && ./configure \
        --prefix=/opt/ffmpeg \
        --disable-gpl \
        --disable-nonfree \
        --enable-shared \
        --disable-static \
        --disable-autodetect \
        --enable-zlib \
        --enable-libvorbis \
        --enable-libvpx \
        --enable-libopus \
        --disable-everything \
        --disable-v4l2-m2m \
        --disable-devices \
        --disable-network \
        --disable-programs \
        --enable-ffmpeg \
        --enable-ffprobe \
        --enable-encoder=libvpx_vp8,libvpx_vp9,libvorbis,libopus \
        --enable-decoder=rawvideo,png,pcm_s16le,pcm_s24le,pcm_s32le,pcm_u8 \
        --enable-demuxer=rawvideo,image2,wav,matroska,mov \
        --enable-muxer=webm,matroska,mp4 \
        --enable-parser=png,vp9,opus,vorbis \
        --enable-protocol=file,pipe \
        --enable-filter=scale,format,aformat,aresample,anull,null,copy \
        --enable-bsf=vp9_superframe \
        --disable-doc \
        --disable-htmlpages \
        --disable-manpages \
        --disable-podpages \
        --disable-txtpages \
    && make -j$(nproc) \
    && make install \
    && cd .. \
    && mkdir -p /opt/licenses/ffmpeg \
    && cp ffmpeg-${FFMPEG_VERSION}/COPYING.LGPLv2.1 /opt/licenses/ffmpeg/ \
    && cp ffmpeg-${FFMPEG_VERSION}/LICENSE.md /opt/licenses/ffmpeg/ \
    && rm -rf ffmpeg-${FFMPEG_VERSION} ffmpeg-${FFMPEG_VERSION}.tar.xz; \
    } || { echo "Error: ffmpeg ${FFMPEG_VERSION} download, checksum or build failed"; exit 1; }; \
    cp -P /usr/lib/*/libvpx.so* /opt/ffmpeg/lib/ 2>/dev/null || \
       cp -P /usr/lib/libvpx.so* /opt/ffmpeg/lib/ 2>/dev/null || { echo "Error: libvpx.so not found"; exit 1; } \
    && cp -P /usr/lib/*/libvorbis.so* /usr/lib/*/libvorbisenc.so* /opt/ffmpeg/lib/ 2>/dev/null || \
       cp -P /usr/lib/libvorbis.so* /usr/lib/libvorbisenc.so* /opt/ffmpeg/lib/ 2>/dev/null || { echo "Error: libvorbis.so not found"; exit 1; } \
    && cp -P /usr/lib/*/libogg.so* /opt/ffmpeg/lib/ 2>/dev/null || \
       cp -P /usr/lib/libogg.so* /opt/ffmpeg/lib/ 2>/dev/null || { echo "Error: libogg.so not found"; exit 1; } \
    && cp -P /usr/lib/*/libopus.so* /opt/ffmpeg/lib/ 2>/dev/null || \
       cp -P /usr/lib/libopus.so* /opt/ffmpeg/lib/ 2>/dev/null || { echo "Error: libopus.so not found"; exit 1; }

# Collect copyright files for packages whose files we explicitly copy into the runtime.
# `dpkg -S` resolves paths against the dpkg database, which only tracks files at
# their ORIGINAL locations. /opt/ffmpeg/lib/libvpx.so*, libvorbis.so*, libogg.so*,
# libopus.so* were copied from /usr/lib/, so querying /opt/ffmpeg/lib/ returns
# nothing for them — we must query the /usr/lib/ source paths instead. /bin/bash
# is still at its dpkg-tracked location.
RUN { dpkg -S /bin/bash 2>/dev/null; \
      for f in /usr/lib/*/libvpx.so* /usr/lib/libvpx.so* \
               /usr/lib/*/libvorbis.so* /usr/lib/libvorbis.so* \
               /usr/lib/*/libvorbisenc.so* /usr/lib/libvorbisenc.so* \
               /usr/lib/*/libogg.so* /usr/lib/libogg.so* \
               /usr/lib/*/libopus.so* /usr/lib/libopus.so*; do \
        [ -e "$f" ] && dpkg -S "$f" 2>/dev/null; \
      done; \
    } | awk -F: '{print $1}' \
      | sort -u > /opt/licenses/dpkg/runtime-pkgs.txt \
    && while read pkg; do \
        [ -f "/usr/share/doc/${pkg}/copyright" ] && \
          cp "/usr/share/doc/${pkg}/copyright" "/opt/licenses/dpkg/${pkg}.copyright"; \
      done < /opt/licenses/dpkg/runtime-pkgs.txt

ENV PATH="/opt/ffmpeg/bin${PATH:+:${PATH}}"
ENV LD_LIBRARY_PATH="/opt/ffmpeg/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# Create directories for the nvs user (UID 1000 in NVIDIA distroless)
RUN mkdir -p /app /app/artifacts /app/.cache \
    && chown -R 1000:1000 /app \
    && chmod -R 755 /app

# Install the lock-resolved runtime dependencies using uv. --no-default-groups
# excludes the PEP 735 dev group (hypothesis, pre-commit) so dev-only tooling
# does not leak into the runtime image; the test/dev extras are not installed
# here either.
COPY pyproject.toml uv.lock .
RUN uv sync --active --locked --no-install-project --no-default-groups --extra botorch --extra accuracy

# Copy the rest of the application. The single interned wheel carries both the
# Python frontend and the native aiperf-runner (package data) — no separate
# aiperf_rust/aiperf-runner wheel.
#
# The [botorch] extra (optuna-integration, botorch, gpytorch, torch) ships in the
# runtime image so cluster-side adaptive search gets the GP-backed sampler.
# Without it BayesianSearchPlanner silently degrades to Optuna's TPE sampler at
# runtime -- the search still runs, so the only signal is a WARNING buried in the
# sweep-controller log.
#
# The [accuracy] extra (sympy, lighteval, latex2sympy2-extended,
# antlr4-python3-runtime, exact pins) ships in the runtime image so the
# `python` grading engine (the per-grader default for every grader not proven
# equivalent to Python AIPerf's) can run
# Python AIPerf's vendored graders in a helper
# process of the finalizing controller. Without it every
# in-cluster `python`-engine accuracy run refuses before dispatch with
# grader_pin_mismatch.
#
# The botorch and accuracy dependency sets, including torch, are resolved from
# uv.lock so the image build cannot select a newer incompatible release from an
# index.
COPY --from=wheel-builder /dist /dist
COPY --from=wheel-builder /mock-bin/aiperf-mock-server /opt/aiperf/venv/bin/aiperf-mock-server
RUN WHEEL=$(ls /dist/aiperf-*.whl) \
    && uv pip install --no-deps "aiperf[botorch,accuracy] @ file://${WHEEL}" \
    && rm -rf /dist /workspace/pyproject.toml

# Remove setuptools as it is not needed for the runtime image. Nothing imported
# by the runtime entry points (the aiperf CLI, the operator roles, the results
# server, the dash dashboard) touches setuptools/pkg_resources -- dash only
# declares it as a
# metadata dependency and its sole pkg_resources user is the build-time
# component_generator. Must stay after every install in this stage so nothing
# reinstalls it before the runtime venv COPY.
RUN uv pip uninstall setuptools

# The builtin tokenizer is native (tiktoken-rs embeds its o200k_base vocabulary), so no
# encoding needs pre-caching. The Python `tiktoken` package is not a dependency, so
# importing it here fails the build. Keep the (empty) cache dir the runtime stage copies.
RUN mkdir -p /opt/tiktoken_cache

############################################
######### Python License Collector #########
############################################
FROM env-builder AS python-licenses

COPY tools/generate_python_attributions.py /tmp/generate_python_attributions.py
COPY tools/requirements.licenses.txt /tmp/requirements.licenses.txt
COPY tools/requirements.cyclonedx.txt /tmp/requirements.cyclonedx.txt
COPY tools/licenses.toml /tmp/licenses.toml

# Layer 1: pip-licenses — snapshot venv diff to exclude the tool itself from output
RUN uv pip list --format=freeze | awk -F== '{print $1}' | sort > /tmp/venv-before.txt \
    && uv pip install -r /tmp/requirements.licenses.txt \
    && uv pip list --format=freeze | awk -F== '{print $1}' | sort > /tmp/venv-after.txt \
    && IGNORE=$(comm -13 /tmp/venv-before.txt /tmp/venv-after.txt | tr '\n' ' ') \
    && mkdir -p /opt/licenses/python \
    && pip-licenses \
        --ignore-packages $IGNORE \
        --format=json \
        --with-license-file \
        --output-file=/opt/licenses/python/licenses.json \
    && pip-licenses \
        --ignore-packages $IGNORE \
        --format=json-license-finder \
        --output-file=/opt/licenses/python/ATTRIBUTIONS-Python.json \
    && pip-licenses \
        --ignore-packages $IGNORE \
        --from=all \
        --format=json \
        --output-file=/tmp/license-sources.json \
    && python3 /tmp/generate_python_attributions.py \
        /opt/licenses/python/licenses.json \
        /tmp/license-sources.json \
        /opt/licenses/python/ATTRIBUTIONS-Python.md \
        /opt/licenses/python/python-deps.csv \
        /tmp/licenses.toml \
    && rm /tmp/venv-before.txt /tmp/venv-after.txt /tmp/license-sources.json

# Layer 2: cyclonedx-bom via uvx — installs in isolated env, scans specified venv only.
# Fully pinned (tool + transitive deps) in requirements.cyclonedx.txt for reproducible builds.
RUN uvx --with-requirements /tmp/requirements.cyclonedx.txt --from cyclonedx-bom==9.0.2 cyclonedx-py environment /opt/aiperf/venv/bin/python \
    --output-format JSON \
    --output-file /opt/licenses/python/sbom.cdx.json

# Layer 3: dpkg attribution CSV for runtime-distributed system packages
COPY tools/generate_dpkg_attributions.py /tmp/generate_dpkg_attributions.py
RUN python3 /tmp/generate_dpkg_attributions.py \
    /opt/licenses/dpkg/runtime-pkgs.txt \
    /opt/licenses/dpkg/dpkg-deps.csv \
    /tmp/licenses.toml

# Export-only stage: scratch-based so `docker buildx build --target
# licenses-artifact --output type=local,dest=<dir>` writes only the license
# tree (a few MB) instead of the ~1.3 GB python-licenses filesystem.
FROM scratch AS licenses-artifact
COPY --from=python-licenses /opt/licenses/ /

############################################
############### Test Image #################
############################################
# Test stage: env-builder installs only runtime deps, so reinstall aiperf
# with the [test] extra (pytest, hypothesis, etc.) from the already-built wheel,
# and add curl for server health checks.
FROM env-builder AS test

COPY --from=wheel-builder /dist /tmp/dist
RUN WHEEL=$(ls /tmp/dist/aiperf-*.whl) \
    && uv pip install "aiperf[test] @ file://${WHEEL}" \
    && rm -rf /tmp/dist

RUN apt-get update -y && \
    apt-get install -y curl && \
    rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/aiperf/venv \
    PATH="/opt/aiperf/venv/bin:${PATH}" \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken_cache

ENTRYPOINT ["/bin/bash", "-c"]

############################################
############# Runtime Image ################
############################################
FROM nvcr.io/nvidia/distroless/python:3.13-v4.1.4-dev AS runtime

# Include project license and asset attributions
COPY LICENSE ATTRIBUTIONS.md /legal/
# Include the generated third-party license notices of the Rust dependencies
COPY tools/cargo_notices/ /legal/cargo_notices/

# Include dynamically collected third-party licenses
COPY --from=env-builder /opt/licenses/ /licenses/
COPY --from=python-licenses /opt/licenses/python/ATTRIBUTIONS-Python.md /licenses/python/ATTRIBUTIONS-Python.md

# Copy bash with executable permissions preserved using --chmod
COPY --from=env-builder --chown=1000:1000 --chmod=755 /bin/bash /bin/bash

# Copy ffmpeg binaries and libraries (includes libvpx, libvorbis, libogg, libopus)
COPY --from=env-builder --chown=1000:1000 /opt/ffmpeg /opt/ffmpeg
ENV PATH="/opt/ffmpeg/bin${PATH:+:${PATH}}"
ENV LD_LIBRARY_PATH="/opt/ffmpeg/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# Setup the directories with permissions for nvs user
COPY --from=env-builder --chown=1000:1000 /app /app
WORKDIR /app
ENV HOME=/app

# Copy the virtual environment and set up
COPY --from=env-builder --chown=1000:1000 /opt/aiperf/venv /opt/aiperf/venv

# Copy pre-cached tiktoken encoding for zero-network --tokenizer builtin
COPY --from=env-builder --chown=1000:1000 /opt/tiktoken_cache /opt/tiktoken_cache

ENV VIRTUAL_ENV=/opt/aiperf/venv \
    PATH="/opt/aiperf/venv/bin:${PATH}" \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken_cache

# Set bash as entrypoint
ENTRYPOINT ["/bin/bash", "-c"]
