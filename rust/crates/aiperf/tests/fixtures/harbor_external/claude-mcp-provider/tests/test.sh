#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eu

test "$(cat /testbed/claude-answer.txt)" = CLAUDE_PROOF_OK
printf '{"reward":1.0}' > /logs/verifier/reward.json
