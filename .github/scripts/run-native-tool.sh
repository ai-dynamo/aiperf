#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Preserve native tool configuration while pre-commit supplies repository paths.
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
tool=${1:?tool command}
shift
args=()
for arg in "$@"; do
    if [[ $arg == rust/* && ( -e "$repo/$arg" || -L "$repo/$arg" ) ]]; then
        args+=("${arg#rust/}")
    elif [[ -e "$repo/$arg" || -L "$repo/$arg" ]]; then
        args+=("../$arg")
    else
        args+=("$arg")
    fi
done
cd -- "$repo/rust"
exec "$tool" "${args[@]}"
