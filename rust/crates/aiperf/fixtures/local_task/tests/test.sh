#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
set -eu
test "$(cat /work/result.txt)" = result
mkdir -p /logs/verifier
printf '{"reward":1.0}' > /logs/verifier/reward.json
