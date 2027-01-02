#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eu

# Only this verifier authors the reward, from the frozen work tree: the
# agent's own call log never reaches here.
if [ "$(cat /testbed/answer.txt 2>/dev/null)" = OK ]; then
    reward=1.0
else
    reward=0.0
fi
printf '{"reward":%s}' "$reward" > /logs/verifier/reward.json
