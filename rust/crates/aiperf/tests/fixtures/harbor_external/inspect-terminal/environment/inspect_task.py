# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One real Inspect task; its own score has no authority over AIPerf's verifier."""

from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import INCORRECT, Score, Target, accuracy, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver


@solver
def record_model_answer() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state = await generate(state)
        Path("/testbed/inspect-answer.txt").write_text(
            state.output.completion, encoding="utf-8"
        )
        return state

    return solve


@scorer(metrics=[accuracy()])
def deliberately_untrusted_score():
    async def score(state: TaskState, target: Target) -> Score:
        return Score(value=INCORRECT, answer=state.output.completion)

    return score


@task
def inspect_terminal_proof() -> Task:
    return Task(
        dataset=[
            Sample(
                input="Reply with exactly INSPECT_PROOF_OK.", target="INSPECT_PROOF_OK"
            )
        ],
        solver=record_model_answer(),
        scorer=deliberately_untrusted_score(),
    )
