<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ground-truth-aware response fixtures

The mock loads its own JSONL ground truth and matches request prompts; it does
not require or prove that the runner leaked gold over the wire. Read
`crates/mock-server/src/accuracy.rs`, handlers and current accuracy/grader owners.

--accuracy-dataset selects the local file. Per row, prompt/question/input/text
selects the prompt; ground_truth/answer/gold/target selects gold. Optional task
(subject/category), format (benchmark), choices and match_key (match/key/id)
control rollups/rendering/matching. Use the same relevant inputs on both sides
and a stable fragment when the runner wraps prompts.

| Control | Meaning |
| --- | --- |
| --accuracy-format | passthrough default; mmlu/mmlu_pro, gsm8k, math and exact_match formats; row override supported |
| --accuracy-correct-rate | Seeded correct fraction, wrong otherwise |
| --accuracy-cot-rate | Reasoning rendering fraction |
| --accuracy-reasoning-field | Separate reasoning_content versus inline text |
| --accuracy-adversarial-rate | Malformed/challenging answer shapes |
| --accuracy-match | exact/exact_ci/substring/substring_ci after whitespace normalization |

Expected correct shapes include `The answer is (B)`, `#### 42`, math boxed answer
and exact/passthrough gold. Wrong outputs remain grader-plausible. Verdicts derive
from seeded stable matched keys rather than arrival order. Substring matching
prefers the longest contained row key after exact matching; inspect unmatched
counts so a passing run cannot hide a failed prompt join.

--fast does not disable accuracy, but can bypass timing/streaming behaviors needed
by particular adversarial fixtures. Select the actual path for reasoning-only,
null-object SSE, whitespace/case/prose, conflicting-last-match and Unicode tests.
A crash-free run is not proof its parser/grade was correct or the grader executed.

Read `crates/aiperf/tests/e2e/test_accuracy_mock.rs` for worked native recipes and
raw reconstruction. Compare content/reasoning packets and actual parsed grade,
not only the server's intended correctness fraction. GET /accuracy counts matched,
correct/incorrect, unmatched, adversarial, reasoning and per-task outcomes; its
Prometheus aiperf_mock_accuracy_* projection is another output surface.

For a single-pass no-warmup run, raw request counts and live tallies should align;
with warmup/retries they can have different denominators. Record that distinction.
Inspect grade counts and skip/failure policy—skipped grading is not accuracy proof.
Keep datasets and outputs private within the authorized evidence scope.
