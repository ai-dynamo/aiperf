---
name: aiperf-parity-gate
description: Independently verify claims that native AIPerf matches Python AIPerf or another designated reference, through immutable source and meaningful differential behavior evidence.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Parity gate

Use [code review](../aiperf-native-code-review/SKILL.md) for findings/follow-up and
[verification](../aiperf-verification/SKILL.md) for evidence. Do not impose Python
parity on a change that claims another contract. Parity scope comes from the
accepted product requirement, not whichever baseline is easiest to run.

## Establish both sides

Obtain the user-visible outcome, stable candidate/base, exact parity surfaces,
designated reference repository/revision and expected return route. Python AIPerf
releases, its main branch, forks and pinned Harbor releases are different sources;
verify the task's actual designation instead of substituting a current main or a
similarly named fork. Read immutable Git objects or an unchanged pinned checkout.

For each claim record its owner, byte-exact/semantic/structural comparison,
allowed differences, input/default selection and observed outputs. Read executable
producer/consumer source on both sides; specs, issues, prior reports and verdicts
are claims to verify. Search alternate spellings and owners before negative claims.
Investigate intent/history when source is ambiguous. A reference defect requires
an evidence-backed product disposition, not automatic imitation or unilateral fix.

## Prove the actual contract

Use focused deterministic tests, independent reference-derived fixtures and bounded
differential probes. Include default paths, explicit options, errors, side-effect
ordering and all promised output surfaces. Control jitter/seeds and tokenizer/
input/output lengths where timing depends on them. Do not narrow corpus or change
a grader/configuration merely to make the comparison pass.

Record actual reference/candidate executable, source/dependency/environment identity,
commands, counts, mismatches and raw output. Labels such as “locked” or “pin” do
not establish what executed. Protect reference source and running inputs from writes.
A compatible existing binary can be used only with established relevant freshness.
Unavailable libraries/interpreters/proof remain unverified; do not replace a probe
with confident recollection or self-generated expected values.

Send findings as established, preserving attribution and permission boundaries.
Resume the same reviewer for corrections that change behavior, contracts or
required proof. Reassess materially changed
contracts and carry unaffected facts across equivalent-input main merges with
original identities. State verified, refuted, accepted-different and unresolved
claims separately. Pass only when required claims are established or explicitly
revised by authorized product direction; a reviewer cannot waive acceptance or
grant publication/merge authority.
