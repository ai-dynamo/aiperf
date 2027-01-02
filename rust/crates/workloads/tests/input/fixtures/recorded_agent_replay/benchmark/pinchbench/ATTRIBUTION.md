# PinchBench Attribution

This directory contains two task definitions copied from PinchBench for use as recorded-agent replay
workloads: `task_k8s_debugging` and `task_skill_search`, plus the `broken_k8s_deployment.yml` workspace asset
that `task_k8s_debugging` stages.

- Upstream repository: https://github.com/pinchbench/skill
- Upstream commit: `819384ae830492365b8363fc26bc2602e73f216d`
- Upstream license: MIT

The copied task files, their embedded graders and the workspace asset are unchanged and remain attributable to
the PinchBench project. The matching recordings under
`crates/workloads/tests/fixtures/recorded_agent_replay/recordings/` were generated with mini-swe-agent (MIT) using
OpenClaw-conditioned prompt profiles adapted from the MIT-licensed OpenClaw repository; each recording embeds the
exact OpenClaw commit, source paths, adaptation notes and content hashes used for its prompt context.
