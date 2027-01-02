#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run the opt-in SGLang runtime.v1 gRPC interoperability test against upstream
# `sgl-project/sglang` `main`. The server revision floats with `main`; the
# runtime.v1 protocol itself is pinned by the digest below, so an upstream proto
# change fails here instead of silently testing a different contract.
#
# The server speaks runtime.v1 through `--grpc-port` alone. Do not set
# SGLANG_RUST_SERVER: that selects upstream's newer `sglang.api.v1` Rust
# frontend, which does not serve the runtime.v1 methods.
#
# Inputs (environment):
#   AIPERF_SGLANG_RUNTIME_V1_MODEL      model for --model-path (required)
#   AIPERF_SGLANG_RUNTIME_V1_INPUT_IDS  comma-separated valid model token IDs (required)
#   AIPERF_SGLANG_RUNTIME_V1_REVISION   SHA, tag or origin/<branch> to test
#                                       instead of main
#   AIPERF_SGLANG_RUNTIME_V1_PYTHON     Python executable (default: python3)
#   CARGO_TARGET_DIR                    build output (default: under the user
#                                       cache); cargo test builds the binary
# This intentionally provisions no credentials: pass a model path/repository
# that the invoking environment is authorized to load.
set -euo pipefail

readonly SGLANG_ORIGIN=https://github.com/sgl-project/sglang.git
readonly SGLANG_PROTO_PATH=proto/sglang/runtime/v1/sglang.proto
# Single source of truth: aiperf_core::grpc_protocols::sglang::UPSTREAM_PROTO_SHA256
# (crates/core/src/grpc_protocols/sglang.rs). Bump both together with the
# checked-in DTOs; the e2e test asserts the value it receives against the crate
# constant, so a runner/owner mismatch fails the run.
readonly SGLANG_PROTO_SHA256=3e7a78c9d2327530ea22369b2c6159886f720a9887d41a4f2983aebe7f257d2f
SGLANG_PYTHON="${AIPERF_SGLANG_RUNTIME_V1_PYTHON:-python3}"

if ! SGLANG_PYTHON="$(command -v "${SGLANG_PYTHON}")"; then
    echo "AIPERF_SGLANG_RUNTIME_V1_PYTHON must name a Python executable" >&2
    exit 2
fi
readonly SGLANG_PYTHON

if [[ -z "${CARGO_TARGET_DIR:-}" ]]; then
    export CARGO_TARGET_DIR="${XDG_CACHE_HOME:-${HOME}/.cache}/aiperf-targets/sglang-official"
fi

if [[ -z "${AIPERF_SGLANG_RUNTIME_V1_MODEL:-}" ]]; then
    echo "AIPERF_SGLANG_RUNTIME_V1_MODEL must name the model passed to SGLang --model-path" >&2
    exit 2
fi
if [[ -z "${AIPERF_SGLANG_RUNTIME_V1_INPUT_IDS:-}" ]]; then
    echo "AIPERF_SGLANG_RUNTIME_V1_INPUT_IDS must provide comma-separated valid model token IDs" >&2
    exit 2
fi

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | cut -d' ' -f1
    else
        echo "a SHA-256 tool (sha256sum or shasum) is required" >&2
        exit 2
    fi
}

mkdir -p "${XDG_CACHE_HOME:-${HOME}/.cache}"
readonly RUN_ROOT="$(mktemp -d "${XDG_CACHE_HOME:-${HOME}/.cache}/aiperf-sglang-runtime-v1.XXXXXX")"
readonly SGLANG_SOURCE="${RUN_ROOT}/sglang"
server_pid=''

stop_server() {
    if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
        kill "${server_pid}" 2>/dev/null || true
        wait "${server_pid}" 2>/dev/null || true
    fi
    server_pid=''
}

cleanup() {
    stop_server
    rm -rf -- "${RUN_ROOT}"
}
trap cleanup EXIT INT TERM

git clone --no-checkout "${SGLANG_ORIGIN}" "${SGLANG_SOURCE}"
if [[ -n "${AIPERF_SGLANG_RUNTIME_V1_REVISION:-}" ]]; then
    # Resolve the override to a full commit SHA so the e2e's HEAD comparison
    # cannot fail on a tag, branch or short-SHA spelling.
    SGLANG_REVISION="$(git -C "${SGLANG_SOURCE}" rev-parse --verify \
        "${AIPERF_SGLANG_RUNTIME_V1_REVISION}^{commit}")"
else
    # Float to current upstream main.
    git -C "${SGLANG_SOURCE}" fetch --depth 1 origin main
    SGLANG_REVISION="$(git -C "${SGLANG_SOURCE}" rev-parse FETCH_HEAD)"
fi
git -C "${SGLANG_SOURCE}" checkout --detach "${SGLANG_REVISION}"
test -z "$(git -C "${SGLANG_SOURCE}" status --porcelain --untracked-files=all)"

actual_proto_sha256="$(sha256 "${SGLANG_SOURCE}/${SGLANG_PROTO_PATH}")"
if [[ "${actual_proto_sha256}" != "${SGLANG_PROTO_SHA256}" ]]; then
    echo "SGLang ${SGLANG_PROTO_PATH} digest changed at ${SGLANG_REVISION}:" >&2
    echo "  expected ${SGLANG_PROTO_SHA256}" >&2
    echo "  actual   ${actual_proto_sha256}" >&2
    echo "Update the checked-in runtime.v1 DTOs and pinned digest together." >&2
    exit 1
fi

free_port() {
    "${SGLANG_PYTHON}" - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
}

run_mode() {
    local mode="$1"
    local port
    port="$(free_port)"
    local -a server_args=(
        -m sglang.launch_server
        --model-path "${AIPERF_SGLANG_RUNTIME_V1_MODEL}"
        --grpc-port "${port}"
        --stream-interval 1
    )
    if [[ "${mode}" == incremental ]]; then
        server_args+=(--incremental-streaming-output)
    fi
    (
        cd "${SGLANG_SOURCE}"
        # Clear any inherited rust-frontend selection: it would switch the
        # server to the `sglang.api.v1` frontend instead of runtime.v1.
        PYTHONPATH="${SGLANG_SOURCE}/python${PYTHONPATH:+:${PYTHONPATH}}" \
            exec env -u SGLANG_RUST_SERVER -u SGLANG_RUST_BUILD_MODE \
            "${SGLANG_PYTHON}" "${server_args[@]}"
    ) &
    server_pid=$!

    # The engine opens the gRPC port only after the model loads; poll the port
    # and fail fast if the server dies during startup.
    local waited=0
    while (( waited < 1800 )); do
        if "${SGLANG_PYTHON}" -c \
            "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(s.connect_ex(('127.0.0.1', ${port})))"; then
            break
        fi
        if ! kill -0 "${server_pid}" 2>/dev/null; then
            echo "SGLang server exited during startup (${mode})" >&2
            return 1
        fi
        sleep 5
        waited=$((waited + 5))
    done
    if (( waited >= 1800 )); then
        echo "SGLang gRPC port ${port} never opened (${mode})" >&2
        return 1
    fi

    # The filter must be the exact full test path; a partial filter matches
    # zero tests and cargo still exits 0, so refuse anything but one pass.
    local log="${RUN_ROOT}/test-${mode}.log"
    set +e
    AIPERF_SGLANG_RUNTIME_V1_SOURCE="${SGLANG_SOURCE}" \
    AIPERF_SGLANG_RUNTIME_V1_SERVER_PID="${server_pid}" \
    AIPERF_SGLANG_RUNTIME_V1_REVISION="${SGLANG_REVISION}" \
    AIPERF_SGLANG_RUNTIME_V1_PROTO_SHA256="${actual_proto_sha256}" \
    AIPERF_SGLANG_RUNTIME_V1_URL="grpc://127.0.0.1:${port}" \
    AIPERF_SGLANG_RUNTIME_V1_OUTPUT_MODE="${mode}" \
    cargo test --locked -p aiperf --test e2e \
        e2e::test_sglang_runtime_v1_official::official_sglang_runtime_v1_contract \
        -- --ignored --exact >"${log}" 2>&1
    local rc=$?
    set -e
    if [[ ${rc} -ne 0 ]]; then
        echo "official SGLang contract test failed (exit ${rc}); log tail:" >&2
        tail -20 "${log}" >&2
        return 1
    fi
    if ! grep -q "test result: ok. 1 passed" "${log}"; then
        echo "official SGLang contract test did not run exactly once (${mode}); refusing a silent pass" >&2
        tail -20 "${log}" >&2
        return 1
    fi
    grep "test result: ok" "${log}"
    echo "${mode}: passed against ${SGLANG_REVISION} (proto ${actual_proto_sha256})"

    stop_server
}

run_mode cumulative
run_mode incremental
