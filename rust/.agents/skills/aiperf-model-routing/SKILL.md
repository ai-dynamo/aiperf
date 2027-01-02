---
name: aiperf-model-routing
description: Use when assigning models to AIPerf tasks or reviews; maps work to roles, which default to the current session's model and can be overridden per role by the user.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AIPerf Model Routing

Model choice belongs to the user. This skill owns the role vocabulary that other
AIPerf skills use; it names no models and works with zero setup. Apply explicit
user choices for a task first; otherwise route by role.

## Roles

| Role | Used for |
| --- | --- |
| the user's designated strongest reviewer | Final and deep review of consequential change |
| a deep-reasoning model | Hard diagnosis, high-ambiguity contracts, architecture |
| a general implementation model | Ordinary discovery, coding and focused proof |
| a fast, inexpensive model for mechanical work | Inventory, bounded extraction, formatting, readiness checks |
| an independent second-opinion model, from a different model family where available | Independent review and cross-checking another role's conclusion |

**Default:** with no configuration, every role resolves to the model running the
current session.

**Optional override:** to use different models, say so in your own agent
instructions (for example "use model X as the strongest reviewer"), or in the
untracked, gitignored file `rust/.agents/model-roles.local.md`. This skill is
never edited to choose models.

## Choose the cheapest sufficient role

Start with the cheapest role that can do the work and still produce evidence you
can check. Escalate on demonstrated complexity or repeated misses; move
deterministic work down. Keep useful existing context rather than restarting a
lane only to change its model.

## Independence

Independence means a judgment formed from the source, not from another review's
conclusion. Use a different model family where one is available; a mix of families
reduces correlated mistakes but does not replace evidence. When only one model is
available, satisfy an independent second opinion with a fresh session or context
that reads the source rather than the prior conclusion, and record it in the
evidence as "same-model independent review". This does not block the gate.

Block only when the user has explicitly required a distinct model or family for a
gate and it is not available; record the blocked gate rather than substituting.
Use a user-authorized alternative for endpoint or capacity failures and disclose
the substitution.

## Record identity

Set the model and any reasoning depth explicitly at dispatch, using identifiers
discovered from the dispatch tool, never guessed aliases. Record the **requested**
and **observed** identity separately. Runtime metadata or transcripts can establish
observed identity; self-description, session name or the requested alias cannot.
If the effective identity is unavailable, label it unverified; if the user required
a particular model for a gate, resolve that gate accordingly. Do not ask a lane to
prove metadata it cannot access; the dispatcher keeps custody.

Count descendant reviewers in capacity budgets. Model selection never authorizes
an action denied to the parent.
