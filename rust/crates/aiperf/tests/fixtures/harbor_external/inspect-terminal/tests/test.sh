#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eu

# The Inspect scorer intentionally records an incorrect score. Only this
# separate verifier may author the AIPerf reward from the model response,
# which reaches it through the declared answer artifact.
test "$(cat /testbed/inspect-answer.txt)" = INSPECT_PROOF_OK
printf '{"reward":1.0}' > /logs/verifier/reward.json
