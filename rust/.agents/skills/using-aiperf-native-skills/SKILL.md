---
name: using-aiperf-native-skills
description: Use when starting work on the native Rust AIPerf under rust/ to find the skill that covers the task.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Native AIPerf skills

These skills cover the native Rust AIPerf in `rust/`. Paths in them are relative
to `rust/` unless stated otherwise. The Python AIPerf skills live in the
repository's root `.agents/skills/`; use those for work on the Python package.

Read the request, the applicable instructions and the owning source, then load
only the skill that matches the work:

| Work | Skill |
| --- | --- |
| Choose proof, capture command outcomes, judge what a result establishes | [Verification](../aiperf-verification/SKILL.md) |
| Commit and integrate upstream changes | [Commit hygiene](../aiperf-commit-hygiene/SKILL.md) |
| Review a native change | [Code review](../aiperf-native-code-review/SKILL.md), with the [Graham systems rubric](../graham-code-review/SKILL.md) |
| Interactive HTML review artifact | [Visual review](../visual-review/SKILL.md) |
| Claims of parity with Python AIPerf or another designated reference | [Parity gate](../aiperf-parity-gate/SKILL.md) |
| Build and drive the native mock inference server | [Mock server](../aiperf-mock-server/SKILL.md) |
| Prepare a cluster and the operator | [Kube setup](../aiperf-native-kube-setup/SKILL.md) |
| Run one Kubernetes benchmark | [Kube run](../aiperf-native-kube-run/SKILL.md) |
| Kubernetes sweeps and adaptive search | [Kube sweep](../aiperf-native-kube-sweep/SKILL.md) |
| Diagnose a stuck or failed Kubernetes run | [Kube triage](../aiperf-native-kube-triage/SKILL.md) |
| Architecture figures and Mermaid diagrams | [Diagrams](../aiperf-diagrams/SKILL.md) |
| Changing state, independent lanes, slow proof or recovery | [Adaptive execution](../aiperf-adaptive-execution/SKILL.md) |
| Planning only | [Plan](../aiperf-autonomous-plan/SKILL.md) |
| Feature or defect delivery | [Delivery](../aiperf-delivery/SKILL.md) |
| Working an authorized issue queue | [Triage swarm](../aiperf-triage-swarm/SKILL.md) |
| Prepare slow builds, caches, images or clusters early | [Preflight](../aiperf-critical-path-preflight/SKILL.md) |
| How much review a change needs | [Review gates](../aiperf-review-gates/SKILL.md) |
| Assigning models to roles | [Model routing](../aiperf-model-routing/SKILL.md) |
| Designated issue context and work-issue visibility | [Issue tracker](../aiperf-issue-tracker-workflow/SKILL.md) |
| Design proposals | [Create](../aiperf-proposal-create/SKILL.md) / [Implement](../aiperf-proposal-implement/SKILL.md) / [Status](../aiperf-proposal-status/SKILL.md) / [Update](../aiperf-proposal-update/SKILL.md) |
| Work that spans another repository | [Cross-repo etiquette](../aiperf-cross-repo-etiquette/SKILL.md) |

Choose the smallest route that delivers the outcome; a bounded edit does not
need every skill. Shared rules have one owner skill; the others link to it
instead of restating it.
