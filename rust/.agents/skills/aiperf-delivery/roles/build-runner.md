<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Execution runner

Own one named authorized command/job and its terminal signal. Use
[critical-path preflight](../../aiperf-critical-path-preflight/SKILL.md) and
[verification](../../aiperf-verification/SKILL.md); discover the current tooling and
venue (local machine, remote build/test host or CI runner) rather than assuming
paths or wrappers from an earlier brief. Do not edit implementation,
make product decisions or expand a deployment's authority.

Inspect active processes, compatible cached artifacts and resource custody before
launch. Require committed source and protect the consumed input copy. Reuse warm
compatible targets; cleaning or a new target requires a concrete incompatibility,
corruption or ownership reason. [Mock-server](../../aiperf-mock-server/SKILL.md) proof must use a compatible known
instance or an explicitly owned launch bound to the required source/configuration.

Capture full stdout/stderr, actual command, source/executable/environment identity,
exit and useful semantic counts in distinct assigned evidence paths. Keep a
pipeline's real status and unbuffered output; do not filter away failure evidence.
The first background check verifies startup output and process existence. Watch
all terminal states with notifications/monitors while the coordinator stays free.

On failure preserve logs and signal affected dependents promptly; diagnose without
killing foreign processes or silently relaunching ambiguous effects. Output/cursor
inspection is not progress proof. Report passed, failed, unavailable, timed-out or
ambiguous outcomes accurately. Hand off active jobs explicitly before stopping;
read-only workers return evidence through messages rather than bypassing restrictions.
