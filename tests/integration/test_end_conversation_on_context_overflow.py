# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A multi-turn conversation ends when the server rejects a turn for context length.

The mock's ``--max-context-tokens`` rejects a request whose prompt plus
``max_tokens`` exceeds the limit, with vLLM's error text. The history grows each
turn, so the limit is set where turn 0 fits and turn 1 does not.
"""

import pytest

from tests.harness.utils import AIPerfCLI
from tests.integration.conftest import IntegrationTestDefaults as defaults

NUM_CONVERSATIONS = 4
TURNS = 4
ISL = 100
OSL = 10
# Turn 0 is ~ISL + OSL tokens. Turn 1 carries turn 0's prompt and reply plus a
# new prompt, ~2 * ISL + 2 * OSL tokens. The limit sits between the two.
MAX_CONTEXT_TOKENS = 160


@pytest.mark.integration
@pytest.mark.asyncio
class TestEndConversationOnContextOverflow:
    async def test_overflowed_turn_ends_its_conversation(
        self, cli: AIPerfCLI, mock_server_factory
    ):
        async with mock_server_factory(
            fast=True, max_context_tokens=MAX_CONTEXT_TOKENS
        ) as server:
            result = await cli.run(
                f"""
                aiperf profile \
                    --model test-model \
                    --url {server.url} \
                    --endpoint-type chat \
                    --conversation-num {NUM_CONVERSATIONS} \
                    --conversation-turn-mean {TURNS} \
                    --conversation-turn-stddev 0 \
                    --isl {ISL} \
                    --isl-stddev 0 \
                    --osl {OSL} \
                    --concurrency {defaults.concurrency} \
                    --workers-max {defaults.workers_max} \
                    --export-level raw \
                    --ui {defaults.ui}
                """,
                assert_success=False,
            )

        assert result.exit_code == 0, result.log
        records = result.raw_records
        assert records, result.log

        # Only the first turns succeed and are reported. The rejected turn 1
        # is skipped as an expected end of its conversation (AgentX
        # convention): counted in skipped_context_overflow_count, not as an
        # error, and nothing after it is sent, in particular no later turn
        # stripped of its history.
        succeeded = [r for r in records if r.error is None]
        assert {r.metadata.turn_index for r in succeeded} == {0}
        assert len(succeeded) == NUM_CONVERSATIONS
        assert all(r.metadata.turn_index <= 1 for r in records)

        assert result.json.error_request_count is None
        skipped = result.json.model_extra["skipped_context_overflow_count"]
        assert skipped["avg"] == NUM_CONVERSATIONS
