---
name: aiperf-review-gates
description: Scale review to a change's blast radius — one independent review for a bounded fix, three independent initial reviews (Graham, source contract, product alignment) plus a final review by the user's designated strongest reviewer for cross-boundary or product-visible change — with attributable, input-bound carries.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Review gates

Use [code review](../aiperf-native-code-review/SKILL.md) for findings, correction
exchange and evidence reuse. This skill owns the required review sequence,
not another review mechanism.

## Scale the gates to blast radius

Match review cost to what the change can break; do not run the full sequence on a
bounded edit.

| Change | Required review |
| --- | --- |
| Bounded single-file fix, no contract or consumer change | One independent review (Graham or source contract) |
| Cross-module, contract, schema, CLI/engine, transport, dataset or artifact boundary | Three independent initial reviews, then a final review by the user's designated strongest reviewer |
| Product-visible behavior, a security boundary, or any reduction in promised scope | Full sequence; product alignment is mandatory |

When unsure, start with the smallest applicable row and escalate when a finding
crosses a boundary.

## Independent judgments

Provide the outcome, candidate/base identity, source contracts, raw evidence and
prior accepted scope decisions to each reviewer:

1. **Graham:** [systems/code quality](../graham-code-review/SKILL.md), including
   errors, ownership, async behavior and surrounding comment/docstring style.
2. **Source contract:** actual implementation and consumer proof against its
   current owner; use [parity](../aiperf-parity-gate/SKILL.md) only where parity
   is claimed, against the designated reference implementation.
3. **Product alignment:** default user journey, promised output surfaces,
   usability, scope and evidence establishing the requested outcome.

Select each reviewer's model through
[model routing](../aiperf-model-routing/SKILL.md), using an independent
second-opinion model, from a different model family where available, for at
least one judgment. With only one model, use a fresh session or context that
reads the source, not prior conclusions, and record it as "same-model
independent review". Independence means separate source-grounded judgments, not
copies of another review. Read-only reviewers
return findings for attributed persistence. Permission denial is never routed
through a more privileged reviewer or peer.

## Fix and finalize

Deliver actionable findings immediately. Separate demonstrated defects, missing
required proof, hypotheses and out-of-scope suggestions. Resolve disagreements by
reading/probing the decisive source, not by reviewer confidence or seniority.
Fix every Low or higher finding, then re-review: a pass carrying any of them is not
an approval. A pass carrying only nits is approval — merge, then correct simple
documentation or comment nits without a further review round. Return a correction
that changes behavior, contracts or required proof, or a nit that is not a simple
documentation or comment nit, to the same reviewers.

After the required initial gates pass for the applicable candidate inputs, dispatch
a final review by **the user's designated strongest reviewer**. It inspects the cumulative change,
integration seams, finding dispositions and actual completion evidence. Include
default paths, validation/side-effect ordering and interacting filters. With no configuration
that role is the current session's model. Block the gate only when the user
explicitly required a distinct model or family for it and that model is not
available; record the blocked gate and do not silently substitute.
Resolve final findings and obtain affected follow-up before publication; a final
review carrying only nits is resolved after merge.

## Carrying conclusions

Bind each judgment and command to actual consumed inputs. An ancestor's evidence
can carry when the relevant inputs and claim are unchanged; retain its original
identity and record the equivalence justification. A pure main merge does not
erase review facts. Conflict resolutions and edits affecting a reviewer's coverage
receive affected reassessment. Neither SHA equality nor code-only equality proves
that fixtures, generated assets, features, toolchains or environments are equivalent.

Before publication, reconcile current main/PR state, candidate content, the required
gates and required proof. State unexecuted checks honestly. Review success is not
CI success, publication authority, or permission to reduce acceptance; it is the
approval that authorizes merge, not the merge itself.
