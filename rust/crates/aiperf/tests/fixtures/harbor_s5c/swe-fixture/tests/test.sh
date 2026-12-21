#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Synthetic SWE-shaped verifier: 1 when /testbed's answer() returns 42.
cd /testbed || exit 91
if python3 -c 'import sys; sys.path.insert(0, "/testbed"); import app; sys.exit(0 if app.answer() == 42 else 1)'; then
    reward=1
else
    reward=0
fi
mkdir -p /logs/verifier
printf '%s' "$reward" > /logs/verifier/reward.txt
