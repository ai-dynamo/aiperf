#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eu
# TESTS_ONLY_CANARY must not be visible during the agent phase.
test -f /work/submitted.patch
if [ "$(cat /work/buggy.txt)" = fixed ]; then reward=1; else reward=0; fi
mkdir -p /logs/verifier
printf '{"reward":%s}' "$reward" > /logs/verifier/reward.json
# W0-1: a written finite zero remains a valid score despite nonzero exit.
if [ "$reward" = 0 ]; then exit 7; fi
