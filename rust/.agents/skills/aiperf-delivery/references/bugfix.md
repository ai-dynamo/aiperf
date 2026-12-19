<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AIPerf Bugfix Delivery

Use [adaptive execution](../../aiperf-adaptive-execution/SKILL.md) for lifecycle and,
when the user's issue tracker is configured, the
[issue-tracker workflow](../../aiperf-issue-tracker-workflow/SKILL.md) for authorized
issue custody.

Start with a current executable and the smallest reliable failing observation.
Read the owning path, not only the error guard: trace authoring normalization,
workload registration, process/thread completion and artifact consumption. Maintain
competing causes and label source-only theories as reasoned-not-executed.

Reproduce against relevant baseline inputs before assigning stale-binary,
environmental or adopted-main failures to the change. Retain every observed failure,
exact selected scope and real exit. One failed iteration is not a requested multi-run
sample; an internal unit fixture does not establish the real CLI path.

Make the owning correction, not an assertion that freezes the defect or a broad
hardening change that removes supported UX. Use
[Git hygiene](../../aiperf-commit-hygiene/SKILL.md),
[consumer-driven proof](../../aiperf-verification/references/proof.md) and
[independent review](../../aiperf-native-code-review/references/assessment.md). Add a control that would
fail without the fix. Reassess when new evidence contradicts the theory.

Keep an existing AEP coherent if its contract changes; local diagnosis stays in
the run. Close with the actual outcome and remaining limitations, never a passing
wrapper over unexamined raw failure. Publication/merge remain explicit authorized stages.
