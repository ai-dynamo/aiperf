#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build and prove the native Rust vLLM frontend against an external CPU mock.  The
# proof is intentionally process-external: the test receives only the actual
# listener and retains its raw AIPerf artifacts plus mock-engine log.
#
# The external benchmark tree (vLLM sources, launcher, pinned input locks and
# patch) is operator-provided: set AIPERF_VLLM_RUST_GRPC_CPU_EXTERNAL_BENCHMARK_ROOT
# to its root. It is not part of this repository.
set -euo pipefail

# Cargo workspace root (the directory holding the workspace Cargo.toml and the
# proof test). AIPERF_VLLM_RUST_GRPC_CPU_REPOSITORY_ROOT overrides it; it names
# the workspace root (``rust/``), not the git repository root. The default is
# derived from this script's own location (``<workspace>/tools``), so it is
# correct from any working directory and outside a git checkout.
NATIVE_ROOT="${AIPERF_VLLM_RUST_GRPC_CPU_REPOSITORY_ROOT:-}"
if [[ -z "${NATIVE_ROOT}" ]]; then
    NATIVE_ROOT="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
fi
readonly NATIVE_ROOT
readonly EXTERNAL_BENCHMARK_ROOT="${AIPERF_VLLM_RUST_GRPC_CPU_EXTERNAL_BENCHMARK_ROOT:-}"
readonly VLLM_SOURCE="${EXTERNAL_BENCHMARK_ROOT}/sources/vllm/rust"
readonly LAUNCHER="${EXTERNAL_BENCHMARK_ROOT}/campaign/launch_vllm.sh"
readonly INPUTS_LOCK="${EXTERNAL_BENCHMARK_ROOT}/inputs.lock.json"
readonly VLLM_ARCHIVE="${EXTERNAL_BENCHMARK_ROOT}/downloads/vllm.tar.gz"
readonly VLLM_LOCK="${EXTERNAL_BENCHMARK_ROOT}/locks/vllm-Cargo.lock"
readonly VLLM_MOCK_PATCH="${EXTERNAL_BENCHMARK_ROOT}/patches/vllm-mock.patch"
readonly PINNED_VLLM_REPOSITORY='vllm-project/vllm'
readonly PINNED_VLLM_REVISION='e30bf70c5dfb90fd9b31a8f4692b49df9b223704'
readonly PINNED_VLLM_ARCHIVE_SHA256='6bf08ff596b4999692bd9fbb0843d2c19dfc8c0c409f18ebacb4898e780ce066'
readonly PINNED_VLLM_LOCK_SHA256='3c8dc729b91e69b2eec65f12205d4dea7966402d27de1922b4d58fb8605b256e'
readonly PINNED_VLLM_MOCK_PATCH_SHA256='7b27d6b60acc8aac700dca7befb33515b70b110ef5c125f0c40313dbdee531fd'
readonly MODEL='Qwen/Qwen3-0.6B'
readonly DEFAULT_MOCK_PORT=30000
readonly DEFAULT_GRPC_PORT=50051
readonly DEFAULT_DISTRIBUTED_PORT=29550
MOCK_PORT="${AIPERF_VLLM_RUST_GRPC_CPU_MOCK_PORT:-${DEFAULT_MOCK_PORT}}"
GRPC_PORT="${AIPERF_VLLM_RUST_GRPC_CPU_GRPC_PORT:-${DEFAULT_GRPC_PORT}}"
DISTRIBUTED_PORT="${AIPERF_VLLM_RUST_GRPC_CPU_DISTRIBUTED_PORT:-${DEFAULT_DISTRIBUTED_PORT}}"
readonly PROOF_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/aiperf-vllm-rust-grpc-cpu.XXXXXX")"
readonly BENCH_ROOT="${PROOF_ROOT}/bench-root"
readonly RUN_DIR="${PROOF_ROOT}/run"
readonly ARTIFACT_DIR="${PROOF_ROOT}/artifacts"
readonly VLLM_TARGET_DIR="${PROOF_ROOT}/vllm-target"
readonly AIPERF_TARGET_DIR="${PROOF_ROOT}/aiperf-target"
readonly COMPAT_BIN_DIR="${PROOF_ROOT}/compat-bin"
readonly VERIFIED_VLLM_SOURCE="${PROOF_ROOT}/verified-vllm-source"
readonly PROOF_LAUNCHER="${PROOF_ROOT}/launch_vllm.sh"
launcher_pid=''
frontend_pid=''
mock_pid=''
owned_frontend_pid=''
owned_mock_pid=''
owned_frontend_starttime=''
owned_mock_starttime=''
owned_frontend_executable=''
owned_mock_executable=''
observed_mock_starttime=''
observed_mock_executable=''

die() {
    echo "run-vllm-rust-grpc-cpu: $*" >&2
    exit 2
}

port_is_listening() {
    (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null
}

require_tcp_port() {
    local name="$1"
    local value="$2"
    [[ "${value}" =~ ^[1-9][0-9]{0,4}$ ]] && (( 10#${value} <= 65535 )) \
        || die "${name} must be a TCP port in 1..65535"
}

validate_selected_ports() {
    require_tcp_port 'AIPERF_VLLM_RUST_GRPC_CPU_MOCK_PORT' "${MOCK_PORT}"
    require_tcp_port 'AIPERF_VLLM_RUST_GRPC_CPU_GRPC_PORT' "${GRPC_PORT}"
    require_tcp_port 'AIPERF_VLLM_RUST_GRPC_CPU_DISTRIBUTED_PORT' "${DISTRIBUTED_PORT}"
    [[ "${MOCK_PORT}" != "${GRPC_PORT}" \
        && "${MOCK_PORT}" != "${DISTRIBUTED_PORT}" \
        && "${GRPC_PORT}" != "${DISTRIBUTED_PORT}" ]] \
        || die 'selected external CPU benchmark vLLM ports must be distinct'
}

require_external_benchmark_root() {
    [[ -n "${EXTERNAL_BENCHMARK_ROOT}" ]] \
        || die 'AIPERF_VLLM_RUST_GRPC_CPU_EXTERNAL_BENCHMARK_ROOT must name the external CPU benchmark root'
}

materialize_proof_launcher() {
    command -v python3 >/dev/null || die 'external CPU benchmark launcher substitution requires python3'
    python3 - "${LAUNCHER}" "${PROOF_LAUNCHER}" \
        "${MOCK_PORT}" "${GRPC_PORT}" "${DISTRIBUTED_PORT}" <<'PY'
import os
import re
import stat
import sys

def open_source_nofollow(path):
    if hasattr(os, "O_NOFOLLOW"):
        return os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    if os.name != "nt":
        raise SystemExit("launcher no-follow reads are unavailable on this host")
    # Git Bash unit harnesses use native Windows Python. Open the reparse point
    # itself and inspect that SAME handle, never lstat followed by a racy open.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                      wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    information = kernel.GetFileInformationByHandleEx
    information.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    information.restype = wintypes.BOOL

    class AttributeTag(ctypes.Structure):
        _fields_ = [("attributes", wintypes.DWORD), ("tag", wintypes.DWORD)]

    handle = create(path, 0x80000000, 7, None, 3, 0x00200000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        attributes = AttributeTag()
        if not information(handle, 9, ctypes.byref(attributes), ctypes.sizeof(attributes)):
            raise ctypes.WinError(ctypes.get_last_error())
        if attributes.attributes & 0x400:
            raise SystemExit("external CPU benchmark launcher is a reparse point")
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        handle = None  # Ownership transferred to the CRT descriptor.
        return descriptor
    finally:
        if handle is not None:
            close(handle)


source, destination, mock_port, grpc_port, distributed_port = sys.argv[1:]
source_fd = open_source_nofollow(source)
with os.fdopen(source_fd, encoding="utf-8") as stream:
    source_stat = os.fstat(stream.fileno())
    if not stat.S_ISREG(source_stat.st_mode):
        raise SystemExit(f"external CPU benchmark launcher is not a regular file: {source}")
    launcher = stream.read()

fragments = {
    "--port 30000": f"--port {mock_port}",
    "--grpc-port 50051": f"--grpc-port {grpc_port}",
    "--handshake-port 29550": f"--handshake-port {distributed_port}",
}
pattern = re.compile(
    r"(?<![A-Za-z0-9_-])(?P<fragment>"
    + "|".join(re.escape(fragment) for fragment in fragments)
    + r")(?=$|[\s;|&<>()])"
)
counts = {fragment: 0 for fragment in fragments}
rewritten = []
for line in launcher.splitlines(keepends=True):
    comment_start = next(
        (
            index
            for index, character in enumerate(line)
            if character == "#" and (index == 0 or line[index - 1].isspace())
        ),
        len(line),
    )
    command, comment = line[:comment_start], line[comment_start:]
    for match in pattern.finditer(command):
        counts[match.group("fragment")] += 1
    rewritten.append(
        pattern.sub(lambda match: fragments[match.group("fragment")], command)
        + comment
    )

for expected, replacements in counts.items():
    if replacements != 1:
        raise SystemExit(
            f"external CPU benchmark launcher must contain exactly one {expected} fragment; "
            f"found {replacements}"
        )

destination_fd = os.open(
    # O_EXCL also rejects existing (including dangling reparse-point) paths on
    # Windows; CREATE_NEW must succeed, never open an existing destination.
    destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o700
)
with os.fdopen(destination_fd, "w", encoding="utf-8", newline="\n") as stream:
    stream.write("".join(rewritten))
PY
}

sha256_file() {
    sha256sum "$1" | awk '{print $1}'
}

manifest_value() {
    command -v python3 >/dev/null || die 'external CPU benchmark source verification requires python3'
    python3 - "${INPUTS_LOCK}" "$@" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    value = json.load(stream)
for key in sys.argv[2:]:
    value = value[key]
if not isinstance(value, str):
    raise SystemExit(f"manifest value is not a string: {value!r}")
print(value)
PY
}

validate_pinned_source() {
    [[ -f "${INPUTS_LOCK}" ]] || die "external CPU benchmark inputs lock is unavailable at ${INPUTS_LOCK}"
    [[ -f "${VLLM_LOCK}" ]] || die "external CPU benchmark vLLM lock is unavailable at ${VLLM_LOCK}"
    [[ -f "${VLLM_MOCK_PATCH}" ]] || die "external CPU benchmark vLLM mock patch is unavailable at ${VLLM_MOCK_PATCH}"
    [[ "$(manifest_value sources vllm repository)" == "${PINNED_VLLM_REPOSITORY}" ]] \
        || die 'external CPU benchmark inputs lock does not name the pinned vLLM repository'
    [[ "$(manifest_value sources vllm revision)" == "${PINNED_VLLM_REVISION}" ]] \
        || die 'external CPU benchmark inputs lock does not name the pinned vLLM revision'
    [[ "$(manifest_value sources vllm archive_sha256)" == "${PINNED_VLLM_ARCHIVE_SHA256}" ]] \
        || die 'external CPU benchmark inputs lock does not name the pinned vLLM archive hash'
    [[ "$(manifest_value patches_and_locks locks/vllm-Cargo.lock)" == "${PINNED_VLLM_LOCK_SHA256}" ]] \
        || die 'external CPU benchmark inputs lock does not name the pinned vLLM Cargo.lock hash'
    [[ "$(manifest_value patches_and_locks patches/vllm-mock.patch)" == "${PINNED_VLLM_MOCK_PATCH_SHA256}" ]] \
        || die 'external CPU benchmark inputs lock does not name the pinned mock patch hash'
    [[ "$(sha256_file "${VLLM_SOURCE}/Cargo.lock")" == "${PINNED_VLLM_LOCK_SHA256}" ]] \
        || die 'native Rust vLLM source Cargo.lock does not match the pinned lock hash'
    [[ "$(sha256_file "${VLLM_LOCK}")" == "${PINNED_VLLM_LOCK_SHA256}" ]] \
        || die 'external CPU benchmark vLLM lock file hash drifted'
    [[ "$(sha256_file "${VLLM_MOCK_PATCH}")" == "${PINNED_VLLM_MOCK_PATCH_SHA256}" ]] \
        || die 'external CPU benchmark vLLM mock patch hash drifted'
}

verify_materialized_vllm_source() {
    [[ -f "${VLLM_ARCHIVE}" ]] \
        || die "external CPU benchmark vLLM archive is unavailable at ${VLLM_ARCHIVE}; cannot authenticate materialized source"
    [[ "$(sha256_file "${VLLM_ARCHIVE}")" == "${PINNED_VLLM_ARCHIVE_SHA256}" ]] \
        || die 'external CPU benchmark vLLM archive hash drifted'
    mkdir -p "${VERIFIED_VLLM_SOURCE}"
    python3 - "${VLLM_ARCHIVE}" "${VERIFIED_VLLM_SOURCE}" <<'PY'
import sys
import tarfile
from pathlib import PurePosixPath

archive, destination = sys.argv[1:]
with tarfile.open(archive, "r:gz") as stream:
    members = stream.getmembers()
    if not members:
        raise SystemExit("vLLM archive is empty")
    prefix = PurePosixPath(members[0].name).parts[0]
    selected = []
    for member in members:
        path = PurePosixPath(member.name)
        if not path.parts or path.parts[0] != prefix:
            continue
        relative = PurePosixPath(*path.parts[1:])
        if not relative.parts:
            continue
        if relative.is_absolute() or ".." in relative.parts:
            raise SystemExit(f"unsafe archive member: {member.name}")
        member.name = str(relative)
        selected.append(member)
    stream.extractall(destination, members=selected, filter="data")
PY
    git -C "${VERIFIED_VLLM_SOURCE}" init --quiet
    git -C "${VERIFIED_VLLM_SOURCE}" apply --check "${VLLM_MOCK_PATCH}"
    git -C "${VERIFIED_VLLM_SOURCE}" apply "${VLLM_MOCK_PATCH}"
    cp "${VLLM_LOCK}" "${VERIFIED_VLLM_SOURCE}/rust/Cargo.lock"
    diff -qr --exclude=.git "${VERIFIED_VLLM_SOURCE}/rust" "${EXTERNAL_BENCHMARK_ROOT}/sources/vllm/rust" >/dev/null \
        || die 'materialized native Rust vLLM source differs from pinned archive, patch, and lock'
}

frontend_owns_grpc_listener() {
    local pid="$1"
    local port_hex
    printf -v port_hex '%04X' "${GRPC_PORT}"
    local -a listener_inodes=()
    mapfile -t listener_inodes < <(
        awk -v port="${port_hex}" '
            $4 == "0A" {
                count = split($2, address, ":");
                if (toupper(address[count]) == port) print $10;
            }
        ' /proc/net/tcp /proc/net/tcp6 2>/dev/null
    )
    local fd target inode
    for fd in "/proc/${pid}/fd/"*; do
        target="$(readlink "${fd}" 2>/dev/null || true)"
        for inode in "${listener_inodes[@]}"; do
            [[ "${target}" == "socket:[${inode}]" ]] && return 0
        done
    done
    return 1
}

require_vacant_launcher_ports() {
    local port
    for port in "${MOCK_PORT}" "${GRPC_PORT}" "${DISTRIBUTED_PORT}"; do
        ! port_is_listening "${port}" \
            || die "external CPU benchmark vLLM launcher requires vacant localhost port ${port}; refusing an unrelated listener"
    done
}

process_starttime() {
    awk '{print $22}' "/proc/$1/stat" 2>/dev/null
}

process_executable() {
    readlink -f "/proc/$1/exe" 2>/dev/null
}

process_identity_matches() {
    local pid="$1"
    local expected_starttime="$2"
    local expected_executable="$3"
    [[ -n "${expected_starttime}" && -n "${expected_executable}" ]] \
        && [[ "$(process_starttime "${pid}")" == "${expected_starttime}" ]] \
        && [[ "$(process_executable "${pid}")" == "${expected_executable}" ]]
}

stop_owned_process() {
    local label="$1"
    local pid="$2"
    local starttime="$3"
    local executable="$4"
    process_identity_matches "${pid}" "${starttime}" "${executable}" || return 0
    kill -TERM "${pid}" 2>/dev/null || true
    local _
    for _ in {1..50}; do
        process_identity_matches "${pid}" "${starttime}" "${executable}" || return 0
        sleep 0.1
    done
    process_identity_matches "${pid}" "${starttime}" "${executable}" \
        && kill -KILL "${pid}" 2>/dev/null || true
    for _ in {1..50}; do
        process_identity_matches "${pid}" "${starttime}" "${executable}" || return 0
        sleep 0.1
    done
    echo "run-vllm-rust-grpc-cpu: ${label} PID ${pid} survived cleanup" >&2
    return 1
}

stop_launcher() {
    local cleanup_failed=0
    stop_owned_process \
        'native vLLM frontend' "${owned_frontend_pid}" \
        "${owned_frontend_starttime}" "${owned_frontend_executable}" \
        || cleanup_failed=1
    stop_owned_process \
        'native vLLM mock-engine' "${owned_mock_pid}" \
        "${owned_mock_starttime}" "${owned_mock_executable}" \
        || cleanup_failed=1
    if [[ -n "${launcher_pid}" ]] && kill -0 "${launcher_pid}" 2>/dev/null; then
        kill "${launcher_pid}" 2>/dev/null || true
        wait "${launcher_pid}" 2>/dev/null || true
    fi
    launcher_pid=''
    return "${cleanup_failed}"
}
trap stop_launcher EXIT INT TERM

validate_selected_ports
require_external_benchmark_root
readonly MOCK_PORT GRPC_PORT DISTRIBUTED_PORT
[[ "$(uname -m)" == 'x86_64' ]] || die "external CPU proof requires an x86_64 host"
[[ -d "${VLLM_SOURCE}" ]] || die "native Rust vLLM source is unavailable at ${VLLM_SOURCE}"
[[ -f "${VLLM_SOURCE}/Cargo.toml" ]] || die "native Rust vLLM workspace is unavailable at ${VLLM_SOURCE}"
[[ -f "${LAUNCHER}" ]] || die "external CPU benchmark native frontend launcher is unavailable at ${LAUNCHER}"
validate_pinned_source
verify_materialized_vllm_source
materialize_proof_launcher
require_vacant_launcher_ports

if [[ -z "${AIPERF_NATIVE_BIN:-}" ]]; then
    (
        cd "${NATIVE_ROOT}"
        CARGO_TARGET_DIR="${AIPERF_TARGET_DIR}" cargo build --locked -p aiperf
    )
    AIPERF_NATIVE_BIN="${AIPERF_TARGET_DIR}/debug/aiperf"
fi
[[ -x "${AIPERF_NATIVE_BIN}" ]] || die 'AIPERF_NATIVE_BIN must name an executable native aiperf binary'
export AIPERF_NATIVE_BIN

mkdir -p "${BENCH_ROOT}/bin" "${BENCH_ROOT}/tokenizer" "${RUN_DIR}" "${ARTIFACT_DIR}" "${COMPAT_BIN_DIR}"
cp -a "${EXTERNAL_BENCHMARK_ROOT}/tokenizer/." "${BENCH_ROOT}/tokenizer/"

# The external CPU benchmark image omits numactl even though its checked-in
# launcher uses it.  Keep the actual launcher and its frontend/mock commands,
# but provide a proof-local flag-stripping shim when that host dependency is
# absent.  A real numactl, when installed, remains preferred.
if ! command -v numactl >/dev/null; then
    printf '%s\n' \
        '#!/usr/bin/env bash' \
        'set -euo pipefail' \
        'while [[ "$#" -gt 0 && "$1" == --* ]]; do shift; done' \
        'exec "$@"' \
        > "${COMPAT_BIN_DIR}/numactl"
    chmod 0755 "${COMPAT_BIN_DIR}/numactl"
    echo 'run-vllm-rust-grpc-cpu: numactl is absent; using proof-local compatibility shim' >&2
fi

(
    cd "${VLLM_SOURCE}"
    CARGO_TARGET_DIR="${VLLM_TARGET_DIR}" \
        cargo build --release --locked -p vllm-cmd -p vllm-mock-engine
)
cp "${VLLM_TARGET_DIR}/release/vllm-rs" "${BENCH_ROOT}/bin/vllm-rs"
cp "${VLLM_TARGET_DIR}/release/vllm-mock-engine" "${BENCH_ROOT}/bin/vllm-mock-engine.native"
file "${BENCH_ROOT}/bin/vllm-rs" | grep -q 'x86-64' || die 'vllm-rs was not built for x86_64'
file "${BENCH_ROOT}/bin/vllm-mock-engine.native" | grep -q 'x86-64' || die 'vllm-mock-engine was not built for x86_64'

# The campaign launcher intentionally exports RUST_LOG=warn.  Preserve its
# launch contract while restoring info logs only in the mock child, whose
# deterministic request/abort facts are part of this proof's raw evidence.
printf '%s\n' \
    '#!/usr/bin/env bash' \
    'exec env RUST_LOG=info "$(dirname "$0")/vllm-mock-engine.native" "$@" --log-requests' \
    > "${BENCH_ROOT}/bin/vllm-mock-engine"
chmod 0755 "${BENCH_ROOT}/bin/vllm-mock-engine"

require_vacant_launcher_ports
(
    export BENCH_ROOT
    export PATH="${COMPAT_BIN_DIR}:${PATH}"
    exec bash "${PROOF_LAUNCHER}" "${RUN_DIR}"
) &
launcher_pid=$!

for _ in $(seq 1 300); do
    if [[ -s "${RUN_DIR}/frontend.pid" && -s "${RUN_DIR}/mock.pid" ]]; then
        frontend_pid="$(<"${RUN_DIR}/frontend.pid")"
        mock_pid="$(<"${RUN_DIR}/mock.pid")"
        if kill -0 "${frontend_pid}" 2>/dev/null \
            && kill -0 "${mock_pid}" 2>/dev/null \
            && frontend_owns_grpc_listener "${frontend_pid}"; then
            break
        fi
    fi
    sleep 0.2
done
[[ -n "${frontend_pid}" ]] && kill -0 "${frontend_pid}" 2>/dev/null \
    || die "native vLLM frontend process did not become available; see ${RUN_DIR}/frontend.log"
[[ -n "${mock_pid}" ]] && kill -0 "${mock_pid}" 2>/dev/null \
    || die "native vLLM mock-engine process did not become available; see ${RUN_DIR}/mock.log"
frontend_owns_grpc_listener "${frontend_pid}" \
    || die "native vLLM frontend PID ${frontend_pid} does not own gRPC listener ${GRPC_PORT}; see ${RUN_DIR}/frontend.log"
owned_frontend_pid="${frontend_pid}"
owned_frontend_starttime="$(process_starttime "${frontend_pid}")"
owned_frontend_executable="$(process_executable "${frontend_pid}")"
observed_mock_starttime="$(process_starttime "${mock_pid}")"
observed_mock_executable="$(process_executable "${mock_pid}")"
[[ -n "${owned_frontend_starttime}" && -n "${owned_frontend_executable}" ]] \
    || die "native vLLM frontend PID ${frontend_pid} identity could not be recorded"
[[ -n "${observed_mock_starttime}" && -n "${observed_mock_executable}" ]] \
    || die "native vLLM mock-engine PID ${mock_pid} identity could not be recorded"

(
    cd "${NATIVE_ROOT}"
    AIPERF_VLLM_RUST_GRPC_CPU_SOURCE="${VLLM_SOURCE}" \
    AIPERF_VLLM_RUST_GRPC_CPU_URL="grpc://127.0.0.1:${GRPC_PORT}" \
    AIPERF_VLLM_RUST_GRPC_CPU_MODEL="${MODEL}" \
    AIPERF_VLLM_RUST_GRPC_CPU_INPUTS_LOCK="${INPUTS_LOCK}" \
    AIPERF_VLLM_RUST_GRPC_CPU_EXPECTED_SOURCE="${VERIFIED_VLLM_SOURCE}/rust" \
    AIPERF_VLLM_RUST_GRPC_CPU_FRONTEND_BINARY="${BENCH_ROOT}/bin/vllm-rs" \
    AIPERF_VLLM_RUST_GRPC_CPU_MOCK_BINARY="${BENCH_ROOT}/bin/vllm-mock-engine.native" \
    AIPERF_VLLM_RUST_GRPC_CPU_FRONTEND_PID="${frontend_pid}" \
    AIPERF_VLLM_RUST_GRPC_CPU_MOCK_PID="${mock_pid}" \
    AIPERF_VLLM_RUST_GRPC_CPU_MOCK_LOG="${RUN_DIR}/mock.log" \
    AIPERF_VLLM_RUST_GRPC_CPU_ARTIFACT_DIR="${ARTIFACT_DIR}" \
    CARGO_TARGET_DIR="${AIPERF_TARGET_DIR}" cargo test --locked -p aiperf --test e2e \
        e2e::test_vllm_rust_grpc_cpu::external_cpu_benchmark_vllm_rust_frontend_contract \
        -- --ignored --exact
)

process_identity_matches \
    "${mock_pid}" "${observed_mock_starttime}" "${observed_mock_executable}" \
    || die "native vLLM mock-engine PID ${mock_pid} identity changed before cleanup ownership"
owned_mock_pid="${mock_pid}"
owned_mock_starttime="${observed_mock_starttime}"
owned_mock_executable="${observed_mock_executable}"

echo "native Rust vLLM CPU proof artifacts: ${ARTIFACT_DIR}"
echo "native Rust vLLM CPU proof logs: ${RUN_DIR}"
