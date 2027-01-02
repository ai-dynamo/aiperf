---
name: aiperf-autonomous-plan
description: Use when an AIPerf feature, architecture change, migration, or cross-component request needs repository-grounded product discovery and an implementation-ready plan before execution.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AIPerf Autonomous Plan

Planning only: establish an implementation-ready route, not execution state.
Do not create execution runs, launch proof jobs, commit or mutate external systems
without the required authority. Respect the harness's planning/approval boundary.

Read current instructions, source, manifests, tests and accepted specifications.
Trace the public journey and owning contracts; inspect partial work and moving
dependencies. Use [cross-repository etiquette](../aiperf-cross-repo-etiquette/SKILL.md)
when source/target identity spans repositories. Search bounded naming variants
before declaring a capability absent. Distinguish observations from hypotheses.

Prefer reusing the actual owner to inventing a parallel abstraction. Compare viable
approaches only where the decision matters, select one and state the tradeoff.
Ask only for genuinely unresolved user decisions; do not outsource routine design
or manufacture alternatives for settled work.

## Plan contract

- Context, user-visible outcome, scope and non-goals.
- Current owners/reusable functions, exact affected paths and accepted contracts.
- Recommended design, migration/removal obligations and material assumptions.
- Coherent implementation slices with dependencies and ownership.
- Acceptance/output-surface matrix, focused checks, hardest required environment,
  success conditions and unavailable-proof consequences.
- Consequential risks/authority, unresolved decisions and first safe action.

Keep planning state lightweight and revise it when evidence changes the route.
Do not invent time estimates or dates. Use the harness-mandated plan location;
otherwise store the plan where the user or project keeps plans, outside source
commits.

For architecture figures read
[the diagram house style](../aiperf-diagrams/SKILL.md).
Show real/proposed ownership and control/data paths; ordinary Markdown plans do
not require rendering pipelines or document bridges.

If explicitly authorized planning updates a governing published proposal, use
[aiperf-proposal-create](../aiperf-proposal-create/SKILL.md) to keep its primary
proposal coherent and [aiperf-proposal-update](../aiperf-proposal-update/SKILL.md)
for lifecycle. Never post proposal comments or copy local progress there.

If the plan assigns work to agents, express model choices as the roles in
[model routing](../aiperf-model-routing/SKILL.md), for example "a deep-reasoning
model" for hard design questions and "a general implementation model" for
ordinary slices. A role the user has not configured resolves to the model running
the current session, so a plan never waits on model setup.

Finish with the recommended plan and unresolved assumptions;
implementation starts only when requested/approved under the active harness.
