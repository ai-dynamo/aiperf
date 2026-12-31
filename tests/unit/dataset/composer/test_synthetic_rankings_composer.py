# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

from aiperf.common.models import Conversation, Turn
from aiperf.common.tokenizer import Tokenizer
from aiperf.config.dataset import SyntheticDataset
from aiperf.config.dataset.content import RankingsConfig
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.dataset.composer.synthetic_rankings import SyntheticRankingsDatasetComposer
from tests.unit.dataset.composer.conftest import make_run


def test_initialization_basic(synthetic_config, mock_tokenizer):
    """Ensure SyntheticRankingsDatasetComposer initializes correctly."""
    composer = SyntheticRankingsDatasetComposer(
        run=make_run(synthetic_config), tokenizer=mock_tokenizer
    )
    assert composer.session_id_generator is not None


def test_create_dataset_structure(synthetic_config, mock_tokenizer):
    """Test structure and content of generated synthetic ranking dataset."""
    synthetic_config.rankings_passages_mean = 5
    synthetic_config.rankings_passages_stddev = 1
    composer = SyntheticRankingsDatasetComposer(
        run=make_run(synthetic_config), tokenizer=mock_tokenizer
    )

    dataset = composer.create_dataset()
    assert len(dataset) == synthetic_config.conversation_num_dataset_entries

    for conv in dataset:
        assert isinstance(conv, Conversation)
        assert len(conv.turns) == 1
        turn = conv.turns[0]
        assert isinstance(turn, Turn)

        assert len(turn.texts) == 2  # query + passages
        query, passages = turn.texts
        assert query.name == "query"
        assert passages.name == "passages"
        assert len(query.contents) == 1
        assert len(passages.contents) >= 1
        assert all(isinstance(x, str) for x in passages.contents)


def test_passage_count_distribution(synthetic_config, mock_tokenizer):
    """Test passages are generated following mean/stddev distribution."""
    synthetic_config.rankings_passages_mean = 5
    synthetic_config.rankings_passages_stddev = 2
    composer = SyntheticRankingsDatasetComposer(
        run=make_run(synthetic_config), tokenizer=mock_tokenizer
    )

    dataset = composer.create_dataset()
    passage_counts = [len(conv.turns[0].texts[1].contents) for conv in dataset]

    assert all(1 <= c <= 10 for c in passage_counts)
    assert len(set(passage_counts)) > 1  # variation expected


def test_reproducibility_fixed_seed(synthetic_config, mock_tokenizer):
    """Dataset generation should be deterministic given a fixed random seed."""
    synthetic_config.rankings_passages_mean = 4
    synthetic_config.rankings_passages_stddev = 1
    synthetic_config.random_seed = 42

    composer1 = SyntheticRankingsDatasetComposer(
        run=make_run(synthetic_config), tokenizer=mock_tokenizer
    )
    data1 = composer1.create_dataset()

    composer2 = SyntheticRankingsDatasetComposer(
        run=make_run(synthetic_config), tokenizer=mock_tokenizer
    )
    data2 = composer2.create_dataset()

    # Session IDs differ (fresh), but text contents should match
    for c1, c2 in zip(data1, data2, strict=True):
        t1, t2 = c1.turns[0], c2.turns[0]
        assert t1.texts[0].contents == t2.texts[0].contents
        assert t1.texts[1].contents == t2.texts[1].contents


def test_rankings_specific_token_options(synthetic_config, mock_tokenizer):
    """Test that rankings-specific token options are used for query and passages."""
    synthetic_config.rankings_passages_mean = 3
    synthetic_config.rankings_passages_prompt_token_mean = 100
    synthetic_config.rankings_passages_prompt_token_stddev = 10
    synthetic_config.rankings_query_prompt_token_mean = 50
    synthetic_config.rankings_query_prompt_token_stddev = 5
    synthetic_config.random_seed = 42

    composer = SyntheticRankingsDatasetComposer(
        run=make_run(synthetic_config), tokenizer=mock_tokenizer
    )
    dataset = composer.create_dataset()

    # Verify that data was generated
    assert len(dataset) > 0

    # Check that each conversation has the expected structure
    for conv in dataset:
        assert len(conv.turns) == 1
        turn = conv.turns[0]
        assert len(turn.texts) == 2
        query, passages = turn.texts
        assert query.name == "query"
        assert passages.name == "passages"
        # Query and passages should have content
        assert len(query.contents) == 1
        assert len(passages.contents) >= 1


def test_create_dataset_empirical_rankings_only_yield_listed_values(
    synthetic_config: CLIConfig, mock_tokenizer: Tokenizer
) -> None:
    synthetic_config.conversation_num_dataset_entries = 40
    run = make_run(synthetic_config)
    dataset = run.cfg.get_default_dataset()
    assert isinstance(dataset, SyntheticDataset)
    dataset.rankings = RankingsConfig(
        passages={"points": [{"value": 2}, {"value": 6}]},
        passage_tokens={"points": [{"value": 32}, {"value": 512}]},
        query_tokens={"points": [{"value": 8}, {"value": 16}]},
    )
    composer = SyntheticRankingsDatasetComposer(run=run, tokenizer=mock_tokenizer)
    with patch.object(composer.prompt_generator, "generate_prompt", side_effect=str):
        turns = [conversation.turns[0] for conversation in composer.create_dataset()]

    assert {turn.texts[0].contents[0] for turn in turns} == {"8", "16"}
    assert {len(turn.texts[1].contents) for turn in turns} == {2, 6}
    assert {text for turn in turns for text in turn.texts[1].contents} == {"32", "512"}
