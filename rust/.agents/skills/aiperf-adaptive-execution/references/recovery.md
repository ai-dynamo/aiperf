<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Run recovery

Recover reality before replaying instructions. Read the selected run authority,
newest user direction, actual HEAD/index/porcelain, retained reports and external
job/PR/resource state. A dying worker's intended changes are not landed changes.
Preserve partial and foreign work.

Classify each uncertain effect: not started, in progress, terminal with evidence,
or ambiguous. Check exact owned identity, logs and actual agent turns before
replacement or retry. A delivery timestamp, failed SSH call or old status does not
prove activity or death. Search retained mirrors before declaring evidence lost.
Use [coordination](coordination.md) for custody.

Retain deterministic failures, form one testable cause, compare appropriate baseline
inputs and retry only affected work. For Kubernetes use
[triage](../../aiperf-native-kube-triage/SKILL.md); for remote proof reconcile capabilities and
job receipts through [preflight](../../aiperf-critical-path-preflight/SKILL.md).

Record the recovery decision and next safe action before mutation. Checkpoint
through [Git hygiene](../../aiperf-commit-hygiene/SKILL.md), then apply
[input-sensitive evidence reuse](../../aiperf-verification/references/evidence.md).
An existing AEP's proposal/lifecycle stays with its owning skills; no AEP comments
or copied local progress. Escalate ambiguous irreversible effects or missing authority,
not routine recoverable work.
