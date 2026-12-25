#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Synthetic SWE-shaped verifier: like SWE-bench Verified's, it fetches its
# grader dependency from PyPI at verify time and scores 0 when it cannot.
# Scores 1 when the dependency installs and /testbed's answer() returns 42.
cd /testbed || exit 91
# Any variable whose name configures a proxy or a trust store, not a fixed
# list, so an unlisted leak (GIT_SSL_CAINFO, NPM_CONFIG_CAFILE, ...) shows.
echo "aiperf-fixture: verifier proxy/CA variables: [$(env | cut -d= -f1 | grep -i -E 'proxy|cert|ca_?bundle|cafile|cainfo|capath' | sort | tr '\n' ' ')]"
echo "aiperf-fixture: verifier pids.max: $(cat /sys/fs/cgroup/pids.max 2>/dev/null || echo unavailable)"
echo "aiperf-fixture: verifier CapBnd: $(grep '^CapBnd:' /proc/self/status | cut -f2)"
echo "aiperf-fixture: verifier NoNewPrivs: $(grep '^NoNewPrivs:' /proc/self/status | cut -f2)"
if python3 /tests/grader.py; then
    reward=1
else
    reward=0
fi
mkdir -p /logs/verifier
printf '%s' "$reward" > /logs/verifier/reward.txt
