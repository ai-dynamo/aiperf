#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eu
test -f /testbed/result.txt
content=$(cat /testbed/result.txt)
mkdir -p /logs/verifier
if [ "$content" = written-by-tool ]; then reward=1; else reward=0; fi
printf '{"reward":%s}' "$reward" > /logs/verifier/reward.json
printf 'verifier graded reward=%s\n' "$reward"
printf 'verifier diagnostic on stderr\n' >&2
