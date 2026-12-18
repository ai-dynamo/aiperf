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
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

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

WORKDIR /workspace

# Copy the entire application
COPY pyproject.toml README.md LICENSE ATTRIBUTIONS.md ./src/ /workspace/

# Build the wheel
RUN uv build --wheel --out-dir /dist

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

# Install build dependencies. The dpkg-installed.txt snapshot was dropped:
# nothing downstream consumes it, and shipping it alongside runtime-pkgs.txt
# in the artifact was misleading (build-only packages that never ship).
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
# still exceeds the lists: muxers add aac_adtstoasc (not an AAC codec),
# --enable-ffmpeg selects 8 more filters, and libavfilter always adds its 4
# buffer source/sink filters (19 filters in all). Verify with
# `ffmpeg -encoders`, not `-codecs`.
#
# dag_jsonl video synthesis (dag_jsonl_media.py) encodes VP9 MP4s here and
# decode-verifies each by piping it out as YUV4MPEG2. That needs the native
# vp9 decoder (with its vp9_superframe_split bsf), the yuv4mpegpipe muxer and
# the wrapped_avframe encoder that muxer consumes; dropping any of them fails
# every video dag_jsonl dataset at load time.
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
ARG FFMPEG_VERSION=9.1
ARG FFMPEG_SHA256=1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433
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
        --enable-encoder=libvpx_vp8,libvpx_vp9,libvorbis,libopus,wrapped_avframe \
        --enable-decoder=rawvideo,png,pcm_s16le,pcm_s24le,pcm_s32le,pcm_u8,vp9 \
        --enable-demuxer=rawvideo,image2,wav,matroska,mov \
        --enable-muxer=webm,matroska,mp4,yuv4mpegpipe \
        --enable-parser=png,vp9,opus,vorbis \
        --enable-protocol=file,pipe \
        --enable-filter=scale,format,aformat,aresample,anull,null,copy \
        --enable-bsf=vp9_superframe,vp9_superframe_split \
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

# Smoke-test the minimal build the way dag_jsonl_media.py drives it: raw RGB on
# pipe:0 -> VP9 MP4 -> YUV4MPEG2 on pipe:1, then check the Y4M is exactly one
# header plus four "FRAME\n" + 64x48 yuv444p frames. Trimming the allowlist
# above below what that path needs then fails the image build here, instead of
# failing every video dag_jsonl dataset at load time. Keep the arguments in
# sync with _encode_mp4 and verify_mp4_decodable.
RUN if [ "${ENABLE_FFMPEG}" != "1" ]; then exit 0; fi; \
    head -c $((64 * 48 * 3 * 4)) /dev/zero \
    | ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 64x48 -r 24.00 -i pipe:0 \
        -an -c:v libvpx-vp9 -pix_fmt yuv420p -deadline realtime -cpu-used 8 \
        -movflags +faststart /tmp/ffmpeg-smoke.mp4 \
    && ffmpeg -v error -i /tmp/ffmpeg-smoke.mp4 \
        -f yuv4mpegpipe -pix_fmt yuv444p -strict -1 pipe:1 > /tmp/ffmpeg-smoke.y4m \
    && head -c 10 /tmp/ffmpeg-smoke.y4m | grep -q '^YUV4MPEG2 ' \
    && [ "$(wc -c < /tmp/ffmpeg-smoke.y4m)" -eq "$(( $(head -n 1 /tmp/ffmpeg-smoke.y4m | wc -c) + 4 * (6 + 64 * 48 * 3) ))" ] \
    && rm -f /tmp/ffmpeg-smoke.mp4 /tmp/ffmpeg-smoke.y4m \
    || { echo "Error: ffmpeg smoke test (VP9 MP4 encode via pipe:0, Y4M decode via pipe:1) failed"; exit 1; }

# Create directories for the nvs user (UID 1000 in NVIDIA distroless)
RUN mkdir -p /app /app/artifacts /app/.cache \
    && chown -R 1000:1000 /app \
    && chmod -R 755 /app

# Install the lock-resolved runtime dependencies using uv. --no-default-groups
# excludes the PEP 735 dev group (hypothesis, pre-commit) so dev-only tooling
# does not leak into the runtime image; the test/dev extras are not installed
# here either.
COPY pyproject.toml uv.lock .
RUN uv sync --active --locked --no-install-project --no-default-groups --extra botorch --extra aws

# Copy the rest of the application.
#
# The [botorch] extra (optuna-integration, botorch, gpytorch, torch) ships in the
# runtime image so cluster-side adaptive search gets the GP-backed sampler.
# Without it BayesianSearchPlanner silently degrades to Optuna's TPE sampler at
# runtime -- the search still runs, so the only signal is a WARNING buried in the
# sweep-controller log.
#
# The botorch dependency set, including torch, is resolved from uv.lock so the
# image build cannot select a newer incompatible release from an index.
#
# The [aws] extra (botocore) ships too so --auth-type sigv4 works in-cluster.
# Without it SigV4RequestSigner raises ImportError at transport init and every
# request to a SigV4-protected endpoint fails, which is the documented EKS/IRSA
# workflow in docs/tutorials/aws-sigv4-auth.md.
COPY --from=wheel-builder /dist /dist
RUN WHEEL=$(ls /dist/aiperf-*.whl) \
    && uv pip install --no-deps "aiperf[botorch,aws] @ file://${WHEEL}" \
    && rm -rf /dist /workspace/pyproject.toml

# Remove setuptools as it is not needed for the runtime image. Nothing imported
# by the runtime entry points (aiperf CLI, kopf operator, results_server, the
# dash dashboard) touches setuptools/pkg_resources -- dash only declares it as a
# metadata dependency and its sole pkg_resources user is the build-time
# component_generator. Must stay after every install in this stage so nothing
# reinstalls it before the runtime venv COPY.
RUN uv pip uninstall setuptools

# Pre-cache tiktoken o200k_base encoding for --tokenizer builtin (MIT license, see ATTRIBUTIONS.md)
RUN mkdir -p /opt/tiktoken_cache \
    && TIKTOKEN_CACHE_DIR=/opt/tiktoken_cache python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"

############################################
######### Python License Collector #########
############################################
FROM env-builder AS python-licenses

COPY tools/generate_python_attributions.py /tmp/generate_python_attributions.py
COPY tools/requirements.licenses.txt /tmp/requirements.licenses.txt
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
    && python3 /tmp/generate_python_attributions.py \
        /opt/licenses/python/licenses.json \
        /opt/licenses/python/ATTRIBUTIONS-Python.md \
        /opt/licenses/python/python-deps.csv \
        /tmp/licenses.toml \
    && rm /tmp/venv-before.txt /tmp/venv-after.txt

# Layer 2: cyclonedx-bom via uvx — installs in isolated env, scans specified venv only
RUN uvx --from cyclonedx-bom cyclonedx-py environment /opt/aiperf/venv/bin/python \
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
# Test stage: env-builder installs only runtime deps now, so reinstall aiperf
# with the [test] extra (pytest, hypothesis, etc.) from the already-built wheel,
# and add the command-line tools the documented commands themselves invoke:
# curl for server health checks, jq for the guides that inspect JSON responses.
FROM env-builder AS test

COPY --from=wheel-builder /dist /tmp/dist
RUN WHEEL=$(ls /tmp/dist/aiperf-*.whl) \
    && uv pip install "aiperf[test,otel,mlflow,wandb] @ file://${WHEEL}" \
    && rm -rf /tmp/dist

RUN apt-get update -y && \
    apt-get install -y curl jq && \
    rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/aiperf/venv \
    PATH="/opt/aiperf/venv/bin:${PATH}" \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken_cache

ENTRYPOINT ["/bin/bash", "-c"]

############################################
############# Runtime Image ################
############################################
FROM nvcr.io/nvidia/distroless/python:3.13-v4.2.1-dev AS runtime

# Include project license and asset attributions
COPY LICENSE ATTRIBUTIONS.md /legal/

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
