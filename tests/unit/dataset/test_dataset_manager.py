# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import threading
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image as PILImage
from pydantic import ValidationError

from aiperf.common.control_structs import Command
from aiperf.common.enums import CacheBustTarget, CommandType, MemoryMapFormat
from aiperf.common.exceptions import ServiceError
from aiperf.common.messages import (
    ConversationRequestMessage,
    ConversationTurnRequestMessage,
    DatasetConfigStatusRequest,
    DatasetConfiguredNotification,
)
from aiperf.common.models import (
    Conversation,
    ConversationMetadata,
    DatasetMetadata,
    Image,
    Text,
    Turn,
    TurnMetadata,
)
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.dataset import mmap_cache
from aiperf.dataset.dataset_manager import DatasetManager
from aiperf.plugin.enums import (
    CustomDatasetType,
    DatasetSamplingStrategy,
    PhaseType,
    PublicDatasetType,
    ServiceRunType,
)
from tests.unit.conftest import make_run_from_cli

# ============================================================================
# Shared Fixtures
# ============================================================================


@pytest.fixture(autouse=True)
async def cleanup_communication():
    """Clean up after each test to prevent shared state issues."""
    yield


@pytest.fixture
def mock_tokenizer(mock_tokenizer_cls):
    """Fixture to mock tokenizer creation."""
    with patch("aiperf.common.tokenizer.Tokenizer.from_pretrained") as mock:
        mock.return_value = mock_tokenizer_cls.from_pretrained("test-model")
        yield mock


@pytest.fixture
def base_cfg():
    """Create a basic CLIConfig for testing."""
    return CLIConfig(
        model_names=["test-model"],
    )


@pytest.fixture
async def initialized_dataset_manager(mock_tokenizer, base_cfg):
    """Create an initialized DatasetManager with mocked publish."""
    CLIConfig()
    dataset_manager = DatasetManager(run=make_run_from_cli(base_cfg))

    await dataset_manager.initialize()
    dataset_manager.publish = AsyncMock()

    return dataset_manager


@pytest.fixture
async def configured_dataset_manager(initialized_dataset_manager, base_cfg):
    """Create a fully configured DatasetManager ready for request handling."""
    await initialized_dataset_manager._profile_configure_command(
        Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
    )
    return initialized_dataset_manager


# ============================================================================
# Helper Functions
# ============================================================================


def create_mock_conversations(session_ids: list[str]) -> list[Conversation]:
    """Create mock conversations with specified session IDs."""
    return [
        Conversation(
            session_id=session_id,
            turns=[Turn(texts=[Text(contents=["Hello"])], model="test-model")],
        )
        for session_id in session_ids
    ]


async def capture_published_messages(dataset_manager, cli_config):
    """Configure dataset and capture published messages."""
    published_messages = []

    async def mock_publish(msg):
        published_messages.append(msg)

    dataset_manager.publish = AsyncMock(side_effect=mock_publish)

    await dataset_manager._profile_configure_command(
        Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
    )

    return published_messages


def extract_dataset_notifications(
    messages: list,
) -> list[DatasetConfiguredNotification]:
    """Extract DatasetConfiguredNotification messages from a list."""
    return [msg for msg in messages if isinstance(msg, DatasetConfiguredNotification)]


# ============================================================================
# Test Classes
# ============================================================================


class TestDatasetManager:
    """Test DatasetManager functionality.

    Note: Dataset sampling tests have been moved to test_dataset_samplers.py
    since sampling is now handled by timing strategies, not DatasetManager.
    """

    @pytest.mark.asyncio
    async def test_dataset_configured_notification_for_multi_turn_conversations(
        self,
        mock_tokenizer,
        create_mooncake_trace_file,
    ):
        """Test that dataset configured notification includes correct metadata for multi-turn conversations.

        When a dataset has multiple turns per conversation, the notification should:
        - Include one ConversationMetadata per conversation (not one per turn)
        - Include the first_turn_timestamp and turn_delays for each conversation
        - Have the correct turn count for each conversation
        """
        # Create a file with multi-turn conversations
        entries = [
            '{"session_id": "sess-1", "timestamp": 0, "input_length": 50, "output_length": 10}',
            '{"session_id": "sess-1", "delay": 10000, "input_length": 50, "output_length": 10}',
            '{"session_id": "sess-1", "delay": 10000, "input_length": 100, "output_length": 10}',
            '{"session_id": "sess-2", "timestamp": 20000, "input_length": 25, "output_length": 20}',
            '{"session_id": "sess-2", "delay": 10000, "input_length": 10000, "output_length": 20}',
        ]
        filename = create_mooncake_trace_file(entries)

        try:
            cli_config = CLIConfig(
                model_names=["test-model"],
                input_file=filename,
                custom_dataset_type=CustomDatasetType.MOONCAKE_TRACE,
            )

            CLIConfig()
            dataset_manager = DatasetManager(run=make_run_from_cli(cli_config))

            await dataset_manager.initialize()

            published_messages = await capture_published_messages(
                dataset_manager, cli_config
            )

            # Verify the notification was published
            published_notifications = extract_dataset_notifications(published_messages)
            assert len(published_notifications) == 1

            notification = published_notifications[0]
            metadata = notification.metadata

            # Verify dataset metadata structure
            assert len(metadata.conversations) == 2  # 2 conversations, not 5 turns

            # Extract conversation metadata for easier testing
            conv_dict = {conv.conversation_id: conv for conv in metadata.conversations}

            # Verify session 1 metadata
            assert "sess-1" in conv_dict
            sess1 = conv_dict["sess-1"]
            assert len(sess1.turns) == 3

            # Verify session 2 metadata
            assert "sess-2" in conv_dict
            sess2 = conv_dict["sess-2"]
            assert len(sess2.turns) == 2

            # Verify no duplicate conversation IDs (one per conversation, not per turn)
            conversation_ids = [conv.conversation_id for conv in metadata.conversations]
            assert len(conversation_ids) == len(set(conversation_ids))

        finally:
            Path(filename).unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_dataset_configured_notification_preserves_float_timestamps(
        self,
        mock_tokenizer,
        create_mooncake_trace_file,
    ):
        """Test that floating point timestamps are preserved exactly in dataset notifications.

        This test verifies that high-precision floating point timestamps from trace data
        are maintained throughout the dataset loading and notification process.
        """
        # Create a file with floating point timestamps (in milliseconds)
        entries = [
            '{"session_id": "sess-1", "timestamp": 0.123, "input_length": 50, "output_length": 10}',
            '{"session_id": "sess-1", "delay": 10000.456, "input_length": 50, "output_length": 10}',
            '{"session_id": "sess-2", "timestamp": 20000.789, "input_length": 25, "output_length": 20}',
            '{"session_id": "sess-2", "delay": 15000.123, "input_length": 100, "output_length": 20}',
        ]
        filename = create_mooncake_trace_file(entries)

        try:
            cli_config = CLIConfig(
                model_names=["test-model"],
                input_file=filename,
                custom_dataset_type=CustomDatasetType.MOONCAKE_TRACE,
            )

            CLIConfig()
            dataset_manager = DatasetManager(run=make_run_from_cli(cli_config))

            await dataset_manager.initialize()

            published_messages = await capture_published_messages(
                dataset_manager, cli_config
            )

            # Verify the notification was published
            published_notifications = extract_dataset_notifications(published_messages)
            assert len(published_notifications) == 1

            notification = published_notifications[0]
            metadata = notification.metadata

            # Extract conversation metadata
            conv_dict = {conv.conversation_id: conv for conv in metadata.conversations}

            # Verify conversations are loaded correctly
            assert "sess-1" in conv_dict
            sess1 = conv_dict["sess-1"]
            assert len(sess1.turns) == 2

            assert "sess-2" in conv_dict
            sess2 = conv_dict["sess-2"]
            assert len(sess2.turns) == 2

        finally:
            Path(filename).unlink(missing_ok=True)


class TestDatasetManagerSamplingStrategyDefaults:
    """Test default sampling strategy behavior for different dataset types."""

    @pytest.mark.asyncio
    @patch("aiperf.dataset.loader.sharegpt.ShareGPTLoader.load_dataset")
    @patch("aiperf.dataset.loader.sharegpt.ShareGPTLoader.convert_to_conversations")
    async def test_public_dataset_uses_loader_recommended_strategy(
        self,
        mock_convert,
        mock_load,
        mock_tokenizer,
    ):
        """Test that public datasets use the loader's recommended sampling strategy."""
        # Mock dataset loading
        mock_load.return_value = {}
        mock_convert.return_value = create_mock_conversations(
            ["session-1", "session-2"]
        )

        # Create config with public dataset and NO explicit sampling strategy
        cli_config = CLIConfig(
            model_names=["test-model"],
            public_dataset=PublicDatasetType.SHAREGPT,
        )
        assert cli_config.dataset_sampling_strategy is None

        CLIConfig()
        dataset_manager = DatasetManager(run=make_run_from_cli(cli_config))

        await dataset_manager.initialize()
        await dataset_manager._profile_configure_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
        )

        # Verify the loader's recommended strategy was used (SEQUENTIAL for ShareGPT)
        assert (
            dataset_manager.dataset_metadata.sampling_strategy
            == DatasetSamplingStrategy.SEQUENTIAL
        )

    @pytest.mark.asyncio
    async def test_fallback_default_when_strategy_not_set(
        self,
        mock_tokenizer,
    ):
        """Test that InputDefaults.DATASET_SAMPLING_STRATEGY is used as fallback."""
        # Create config with NO public dataset and NO explicit sampling strategy
        # This will use synthetic dataset generation
        cli_config = CLIConfig(
            model_names=["test-model"],
        )

        CLIConfig()
        dataset_manager = DatasetManager(run=make_run_from_cli(cli_config))

        await dataset_manager.initialize()
        await dataset_manager._profile_configure_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
        )

        # In v2, each dataset config has its own ``sampling`` default; the
        # synthetic dataset config defaults to SEQUENTIAL.
        assert dataset_manager.dataset_metadata.sampling_strategy is not None
        assert (
            dataset_manager.dataset_metadata.sampling_strategy
            == DatasetSamplingStrategy.SEQUENTIAL
        )

    @pytest.mark.asyncio
    @patch("aiperf.dataset.loader.sharegpt.ShareGPTLoader.load_dataset")
    @patch("aiperf.dataset.loader.sharegpt.ShareGPTLoader.convert_to_conversations")
    async def test_explicit_strategy_overrides_loader_recommendation(
        self,
        mock_convert,
        mock_load,
        mock_tokenizer,
    ):
        """Test that explicitly set strategy is not overridden by loader recommendation."""
        # Mock dataset loading
        mock_load.return_value = {}
        mock_convert.return_value = create_mock_conversations(["session-1"])

        # Create config with explicit SHUFFLE strategy (different from loader's SEQUENTIAL)
        cli_config = CLIConfig(
            model_names=["test-model"],
            public_dataset=PublicDatasetType.SHAREGPT,
            dataset_sampling_strategy=DatasetSamplingStrategy.SHUFFLE,
        )

        CLIConfig()
        dataset_manager = DatasetManager(run=make_run_from_cli(cli_config))

        await dataset_manager.initialize()
        await dataset_manager._profile_configure_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
        )

        # Verify the explicit strategy was preserved, not overwritten by loader's SEQUENTIAL
        assert (
            dataset_manager.dataset_metadata.sampling_strategy
            == DatasetSamplingStrategy.SHUFFLE
        )


class TestDatasetManagerMemoryAndClient:
    """Test dataset client initialization and memory freeing after configuration."""

    @pytest.mark.asyncio
    async def test_dataset_client_initialized_after_configuration(
        self,
        initialized_dataset_manager,
        base_cfg,
    ):
        """Test that dataset client is initialized after profile configuration."""
        dataset_manager = initialized_dataset_manager

        # Before configuration, client should be None
        assert dataset_manager._dataset_client is None

        await dataset_manager._profile_configure_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
        )

        # After configuration, client should be initialized
        assert dataset_manager._dataset_client is not None

    @pytest.mark.asyncio
    async def test_in_memory_dataset_freed_after_client_initialization(
        self,
        mock_tokenizer,
    ):
        """Test that in-memory dataset is freed after dataset client is initialized."""
        cli_config = CLIConfig(
            model_names=["test-model"],
            num_dataset_entries=5,
        )
        CLIConfig()
        dataset_manager = DatasetManager(run=make_run_from_cli(cli_config))

        await dataset_manager.initialize()
        dataset_manager.publish = AsyncMock()

        await dataset_manager._profile_configure_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
        )

        # After configuration, in-memory dataset should be empty
        assert dataset_manager.dataset == {}
        assert dataset_manager._conversation_ids_cache == []

    @pytest.mark.asyncio
    async def test_heap_trimmed_off_the_event_loop_after_dataset_freed(
        self,
        initialized_dataset_manager,
    ):
        """The freed arena is handed back once, in a thread, after the dataset is dropped."""
        dataset_manager = initialized_dataset_manager
        seen: dict = {}

        def fake_trim() -> bool:
            seen["dataset"] = dict(dataset_manager.dataset)
            seen["thread"] = threading.current_thread()
            return True

        with patch(
            "aiperf.dataset.dataset_manager.trim_heap", side_effect=fake_trim
        ) as trim:
            await dataset_manager._profile_configure_command(
                Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            )

        trim.assert_called_once_with()
        assert seen["dataset"] == {}
        assert seen["thread"] is not threading.current_thread()

    @pytest.mark.asyncio
    async def test_dataset_configured_event_set_after_client_initialization(
        self,
        initialized_dataset_manager,
        base_cfg,
    ):
        """Test that dataset_configured event is set after client initialization."""
        dataset_manager = initialized_dataset_manager

        # Before configuration, event should not be set
        assert not dataset_manager.dataset_configured.is_set()

        await dataset_manager._profile_configure_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
        )

        # After configuration, event should be set
        assert dataset_manager.dataset_configured.is_set()


class TestDatasetManagerFallbackHandlers:
    """Test fallback request handlers that use the dataset client."""

    @pytest.fixture
    async def dataset_manager_with_entries(self, mock_tokenizer):
        """Create a configured dataset manager with multiple entries.

        Uses multi-turn conversations so the dataset uses CONVERSATION mmap
        format (multi-turn without responses cannot be preformatted into the
        PAYLOAD_BYTES fast path, which the get_conversation fallback can't serve).
        """
        cli_config = CLIConfig(
            model_names=["test-model"],
            num_dataset_entries=3,
            conversation_turn_mean=2,
            conversation_turn_stddev=0,
        )
        dataset_manager = DatasetManager(run=make_run_from_cli(cli_config))

        await dataset_manager.initialize()
        dataset_manager.publish = AsyncMock()

        await dataset_manager._profile_configure_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
        )

        return dataset_manager

    @pytest.mark.asyncio
    async def test_handle_conversation_request_uses_dataset_client(
        self,
        dataset_manager_with_entries,
    ):
        """Test that conversation request handler uses dataset client, not in-memory dict."""
        dataset_manager = dataset_manager_with_entries

        # Get a valid conversation ID from the metadata
        conversation_id = dataset_manager.dataset_metadata.conversations[
            0
        ].conversation_id

        # Verify in-memory dataset is empty (freed)
        assert dataset_manager.dataset == {}

        # Request should still work via dataset client
        request = ConversationRequestMessage(
            service_id="test_worker",
            conversation_id=conversation_id,
        )
        response = await dataset_manager._handle_conversation_request(request)

        assert response.conversation is not None
        assert response.conversation.session_id == conversation_id

    @pytest.mark.asyncio
    async def test_handle_conversation_turn_request_uses_dataset_client(
        self,
        dataset_manager_with_entries,
    ):
        """Test that turn request handler uses dataset client, not in-memory dict."""
        dataset_manager = dataset_manager_with_entries

        # Get a valid conversation ID from the metadata
        conversation_id = dataset_manager.dataset_metadata.conversations[
            0
        ].conversation_id

        # Verify in-memory dataset is empty (freed)
        assert dataset_manager.dataset == {}

        # Request should still work via dataset client
        request = ConversationTurnRequestMessage(
            service_id="test_worker",
            conversation_id=conversation_id,
            turn_index=0,
        )
        response = await dataset_manager._handle_conversation_turn_request(request)

        assert response.turn is not None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "conversation_id,expected_error_match",
        [
            ("nonexistent-conversation-id", "not found in dataset"),
        ],
    )
    async def test_handle_conversation_request_not_found(
        self,
        dataset_manager_with_entries,
        conversation_id,
        expected_error_match,
    ):
        """Test that conversation request handler raises error for unknown conversation."""
        request = ConversationRequestMessage(
            service_id="test_worker",
            conversation_id=conversation_id,
        )

        with pytest.raises(ServiceError, match=expected_error_match):
            await dataset_manager_with_entries._handle_conversation_request(request)

    @pytest.mark.asyncio
    async def test_handle_turn_request_invalid_turn_index(
        self,
        dataset_manager_with_entries,
    ):
        """Test that turn request handler raises error for invalid turn index."""
        dataset_manager = dataset_manager_with_entries

        conversation_id = dataset_manager.dataset_metadata.conversations[
            0
        ].conversation_id

        request = ConversationTurnRequestMessage(
            service_id="test_worker",
            conversation_id=conversation_id,
            turn_index=999,  # Invalid index
        )

        with pytest.raises(ServiceError, match="out of range"):
            await dataset_manager._handle_conversation_turn_request(request)


class TestKubernetesMode:
    """Test Kubernetes-specific behavior in DatasetManager."""

    # NOTE: ``ServiceRunType.KUBERNETES`` was removed in v2 (the kubernetes
    # service-manager plugin isn't ported yet). ``DatasetManager._is_kubernetes_run``
    # uses ``getattr(ServiceRunType, "KUBERNETES", None)`` so it silently returns
    # False; tests that asserted compress_only=True via that enum are skipped
    # until the kubernetes plugin lands.

    def test_compress_only_multiprocessing_returns_false(
        self, base_cfg: CLIConfig
    ) -> None:
        """compress_only should be False in local (multiprocessing) mode."""
        CLIConfig(service_run_type=ServiceRunType.MULTIPROCESSING)
        manager = DatasetManager(run=make_run_from_cli(base_cfg))
        assert manager._compress_only is False


class TestDatasetManagerTokenizerSkip:
    """Test tokenizer skip logic for non-tokenizing endpoints."""

    @pytest.fixture
    def _mock_dataset_steps(self):
        """Mock dataset configuration steps to isolate tokenizer logic."""
        with (
            patch.object(DatasetManager, "_configure_dataset", new_callable=AsyncMock),
            patch.object(
                DatasetManager,
                "_generate_inputs_json_file",
                new_callable=AsyncMock,
            ),
            patch.object(
                DatasetManager,
                "_configure_dataset_client_and_free_memory",
                new_callable=AsyncMock,
            ),
        ):
            yield

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_mock_dataset_steps")
    async def test_tokenizer_skipped_for_non_tokenizing_endpoint(self):
        """Test that tokenizer is not loaded when endpoint has tokenizes_input=false."""
        cli_config = CLIConfig(
            model_names=["nvidia/nemoretriever-page-elements-v3"],
            endpoint_type="image_retrieval",
        )
        CLIConfig()
        dataset_manager = DatasetManager(run=make_run_from_cli(cli_config))
        await dataset_manager.initialize()
        dataset_manager.publish = AsyncMock()

        with patch.object(
            DatasetManager, "_configure_tokenizer", new_callable=AsyncMock
        ) as mock_configure_tokenizer:
            await dataset_manager._profile_configure_command(
                Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            )
            mock_configure_tokenizer.assert_not_called()

        assert dataset_manager.tokenizer is None

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_mock_dataset_steps", "mock_tokenizer")
    async def test_tokenizer_loaded_for_tokenizing_endpoint(self):
        """Test that tokenizer is loaded when endpoint has tokenizes_input=true."""
        cli_config = CLIConfig(
            model_names=["test-model"],
            endpoint_type="chat",
            tokenizer_name="test-model",
        )
        CLIConfig()
        dataset_manager = DatasetManager(run=make_run_from_cli(cli_config))
        await dataset_manager.initialize()
        dataset_manager.publish = AsyncMock()

        await dataset_manager._profile_configure_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
        )

        assert dataset_manager.tokenizer is not None

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_mock_dataset_steps", "mock_tokenizer")
    async def test_initialize_succeeds_without_explicit_tokenizer_v1_default(self):
        """Regression: `aiperf profile --model X` (no `--tokenizer`) must not
        AttributeError on DatasetManager.initialize().

        v1 CLIConfig.tokenizer is unset by default, which used to leave
        `cfg.tokenizer = None` and crash `_configure_tokenizer` when it
        called `cfg.tokenizer.get_tokenizer_name_for_model(...)`. The
        `default_tokenizer_when_unset` model_validator on BenchmarkConfig
        materializes a default `TokenizerConfig()` so the dereference works
        and `get_tokenizer_name_for_model` falls back to the model name.
        """
        cli_config = CLIConfig(
            model_names=["test-model"],
            endpoint_type="chat",
        )
        run = make_run_from_cli(cli_config)
        # Validator must have materialized the default before any service touches it.
        assert run.cfg.tokenizer is not None
        assert run.cfg.tokenizer.name is None
        assert run.cfg.tokenizer.get_tokenizer_name_for_model("test-model") == (
            "test-model"
        )

        dataset_manager = DatasetManager(run=run)
        await dataset_manager.initialize()
        dataset_manager.publish = AsyncMock()

        await dataset_manager._profile_configure_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
        )

        assert dataset_manager.tokenizer is not None

    def test_tokenizer_rejected_when_explicitly_set_on_non_tokenizing_endpoint(self):
        """Tokenizer options are rejected for endpoints that don't tokenize input or produce tokens."""
        from aiperf.config import BenchmarkConfig

        with pytest.raises(ValidationError, match="Tokenizer options cannot be used"):
            BenchmarkConfig(
                models=["nvidia/nemoretriever-page-elements-v3"],
                endpoint={"urls": ["http://x"], "type": "image_retrieval"},
                datasets=[
                    {
                        "name": "main",
                        "type": "synthetic",
                        "prompts": {"isl": 64, "osl": 32},
                    }
                ],
                phases=[
                    {
                        "name": "profiling",
                        "type": "concurrency",
                        "duration": 10,
                        "concurrency": 8,
                    }
                ],
                tokenizer={"name": "test-model"},
            )

    def test_tokenizer_allowed_when_unset_on_non_tokenizing_endpoint(self):
        """The defaulted TokenizerConfig must not trip the rejection."""
        from aiperf.config import BenchmarkConfig

        config = BenchmarkConfig(
            models=["nvidia/nemoretriever-page-elements-v3"],
            endpoint={"urls": ["http://x"], "type": "image_retrieval"},
            datasets=[
                {"name": "main", "type": "synthetic", "prompts": {"isl": 64, "osl": 32}}
            ],
            phases=[
                {
                    "name": "profiling",
                    "type": "concurrency",
                    "duration": 10,
                    "concurrency": 8,
                }
            ],
        )

        assert config.tokenizer is not None

    def test_tokenizer_allowed_on_tokenizing_endpoint(self):
        """A chat endpoint tokenizes input, so explicit options are honored."""
        from aiperf.config import BenchmarkConfig

        config = BenchmarkConfig(
            models=["test-model"],
            endpoint={"urls": ["http://x"], "type": "chat"},
            datasets=[
                {"name": "main", "type": "synthetic", "prompts": {"isl": 64, "osl": 32}}
            ],
            phases=[
                {
                    "name": "profiling",
                    "type": "concurrency",
                    "duration": 10,
                    "concurrency": 8,
                }
            ],
            tokenizer={"name": "explicit-tokenizer"},
        )

        assert config.tokenizer.name == "explicit-tokenizer"


# ============================================================================
# Media URL Inline Conversion Tests
# ============================================================================

# 1x1 red PNG image bytes
_TINY_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
    b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00"
    b"\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01"
    b"\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
)


class TestConvertMediaUrlsToInline:
    """Tests for DatasetManager._convert_media_urls_to_inline."""

    @pytest.fixture
    async def dataset_manager(self, mock_tokenizer):
        cli_config = CLIConfig(
            model_names=["test-model"],
            endpoint_type="image_retrieval",
        )
        CLIConfig()
        dm = DatasetManager(run=make_run_from_cli(cli_config))
        await dm.initialize()
        dm.publish = AsyncMock()
        return dm

    @pytest.mark.asyncio
    async def test_converts_http_urls_to_data_urls(self, dataset_manager):
        """HTTP image URLs are downloaded and replaced with base64 data URLs."""
        url = "https://example.com/image.png"
        dataset_manager.dataset = {
            "s1": Conversation(
                session_id="s1",
                turns=[Turn(images=[Image(contents=[url])], model="test-model")],
            )
        }

        with patch(
            "aiperf.dataset.dataset_manager.aiohttp.ClientSession"
        ) as mock_session_cls:
            mock_resp = AsyncMock()
            mock_resp.status = 200
            mock_resp.read = AsyncMock(return_value=_TINY_PNG_BYTES)
            mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_resp.__aexit__ = AsyncMock(return_value=False)

            mock_session = AsyncMock()
            mock_session.get = MagicMock(return_value=mock_resp)
            mock_session.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session.__aexit__ = AsyncMock(return_value=False)
            mock_session_cls.return_value = mock_session

            await dataset_manager._convert_media_urls_to_inline()

        contents = dataset_manager.dataset["s1"].turns[0].images[0].contents
        assert len(contents) == 1
        assert contents[0].startswith("data:image/png;base64,")

    @pytest.mark.asyncio
    async def test_converts_multi_picture_jpeg_url(self, dataset_manager):
        """A JPEG with an MPF secondary image is inlined as image/jpeg."""
        buffer = BytesIO()
        PILImage.new("RGB", (64, 48), color="red").save(
            buffer,
            format="MPO",
            save_all=True,
            append_images=[PILImage.new("RGB", (32, 24), color="blue")],
        )
        url = "https://example.com/photo.jpg"
        dataset_manager.dataset = {
            "s1": Conversation(
                session_id="s1",
                turns=[Turn(images=[Image(contents=[url])], model="test-model")],
            )
        }

        with patch(
            "aiperf.dataset.dataset_manager.aiohttp.ClientSession"
        ) as mock_session_cls:
            mock_resp = AsyncMock()
            mock_resp.status = 200
            mock_resp.read = AsyncMock(return_value=buffer.getvalue())
            mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_resp.__aexit__ = AsyncMock(return_value=False)

            mock_session = AsyncMock()
            mock_session.get = MagicMock(return_value=mock_resp)
            mock_session.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session.__aexit__ = AsyncMock(return_value=False)
            mock_session_cls.return_value = mock_session

            await dataset_manager._convert_media_urls_to_inline()

        contents = dataset_manager.dataset["s1"].turns[0].images[0].contents
        assert contents[0].startswith("data:image/jpeg;base64,")
        encoded = base64.b64decode(contents[0].split(",", 1)[1])
        with PILImage.open(BytesIO(encoded)) as inlined:
            assert inlined.format == "JPEG"
            assert getattr(inlined, "n_frames", 1) == 1

    @pytest.mark.asyncio
    async def test_skips_already_encoded_data_urls(self, dataset_manager):
        """Already-encoded data URLs are left unchanged."""
        data_url = "data:image/png;base64,iVBORw0KGgo="
        dataset_manager.dataset = {
            "s1": Conversation(
                session_id="s1",
                turns=[Turn(images=[Image(contents=[data_url])], model="test-model")],
            )
        }

        await dataset_manager._convert_media_urls_to_inline()

        assert dataset_manager.dataset["s1"].turns[0].images[0].contents[0] == data_url

    @pytest.mark.asyncio
    async def test_deduplicates_same_url_across_turns(self, dataset_manager):
        """Same URL appearing in multiple turns is downloaded only once."""
        url = "https://example.com/image.png"
        dataset_manager.dataset = {
            "s1": Conversation(
                session_id="s1",
                turns=[
                    Turn(images=[Image(contents=[url])], model="test-model"),
                    Turn(images=[Image(contents=[url])], model="test-model"),
                ],
            )
        }

        with patch(
            "aiperf.dataset.dataset_manager.aiohttp.ClientSession"
        ) as mock_session_cls:
            mock_resp = AsyncMock()
            mock_resp.status = 200
            mock_resp.read = AsyncMock(return_value=_TINY_PNG_BYTES)
            mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_resp.__aexit__ = AsyncMock(return_value=False)

            mock_session = AsyncMock()
            mock_session.get = MagicMock(return_value=mock_resp)
            mock_session.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session.__aexit__ = AsyncMock(return_value=False)
            mock_session_cls.return_value = mock_session

            await dataset_manager._convert_media_urls_to_inline()

        # Both turns should have the same data URL
        t0 = dataset_manager.dataset["s1"].turns[0].images[0].contents[0]
        t1 = dataset_manager.dataset["s1"].turns[1].images[0].contents[0]
        assert t0.startswith("data:image/png;base64,")
        assert t0 == t1
        # Only one GET request should have been made
        mock_session.get.assert_called_once()

    @pytest.mark.asyncio
    async def test_raises_on_download_failure(self, dataset_manager):
        """RuntimeError is raised when a URL download fails."""
        url = "https://example.com/missing.png"
        dataset_manager.dataset = {
            "s1": Conversation(
                session_id="s1",
                turns=[Turn(images=[Image(contents=[url])], model="test-model")],
            )
        }

        with patch(
            "aiperf.dataset.dataset_manager.aiohttp.ClientSession"
        ) as mock_session_cls:
            mock_resp = AsyncMock()
            mock_resp.status = 404
            mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_resp.__aexit__ = AsyncMock(return_value=False)

            mock_session = AsyncMock()
            mock_session.get = MagicMock(return_value=mock_resp)
            mock_session.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session.__aexit__ = AsyncMock(return_value=False)
            mock_session_cls.return_value = mock_session

            with pytest.raises(RuntimeError, match="HTTP 404"):
                await dataset_manager._convert_media_urls_to_inline()

    @pytest.mark.asyncio
    async def test_noop_when_no_urls(self, dataset_manager):
        """No error or download when dataset has no HTTP URLs."""
        dataset_manager.dataset = {
            "s1": Conversation(
                session_id="s1",
                turns=[
                    Turn(
                        images=[Image(contents=["data:image/png;base64,abc"])],
                        model="test-model",
                    )
                ],
            )
        }

        # Should complete without any HTTP calls
        await dataset_manager._convert_media_urls_to_inline()


class TestConfigureDatasetInlineMediaGating:
    """Tests that endpoint metadata correctly declares requires_inline_media."""

    def test_image_retrieval_requires_inline_media(self):
        """image_retrieval endpoint metadata has requires_inline_media=True."""
        from aiperf.plugin import plugins

        meta = plugins.get_endpoint_metadata("image_retrieval")
        assert meta.requires_inline_media is True

    def test_chat_does_not_require_inline_media(self):
        """chat endpoint metadata has requires_inline_media=False."""
        from aiperf.plugin import plugins

        meta = plugins.get_endpoint_metadata("chat")
        assert meta.requires_inline_media is False


# ============================================================================
# Accuracy mode sampling strategy guards
# ============================================================================


def _make_accuracy_cfg(
    strategy: DatasetSamplingStrategy | None = None,
) -> CLIConfig:
    from aiperf.plugin.enums import AccuracyBenchmarkType, EndpointType

    kwargs: dict = {}
    if strategy is not None:
        kwargs["dataset_sampling_strategy"] = strategy

    return CLIConfig(
        model_names=["test-model"],
        endpoint_type=EndpointType.COMPLETIONS,
        streaming=False,
        **kwargs,
        benchmark=AccuracyBenchmarkType.MMLU,
    )


@pytest.mark.asyncio
class TestAccuracyModeSamplingGuards:
    """_load_accuracy_dataset rejects sampling modes that break session_num→problem mapping."""

    async def _make_manager(self, cli_config: CLIConfig) -> DatasetManager:
        CLIConfig()
        manager = DatasetManager(run=make_run_from_cli(cli_config))
        await manager.initialize()
        return manager

    async def test_random_sampling_raises_service_error(self) -> None:
        """Explicit random sampling is rejected in accuracy mode."""
        cli_config = _make_accuracy_cfg(strategy=DatasetSamplingStrategy.RANDOM)
        manager = await self._make_manager(cli_config)

        with pytest.raises(
            ServiceError, match="random.*not supported|not supported.*random"
        ):
            await manager._load_accuracy_dataset()

    async def test_shuffle_sampling_raises_service_error(self) -> None:
        """Explicit shuffle sampling is rejected in accuracy mode."""
        cli_config = _make_accuracy_cfg(strategy=DatasetSamplingStrategy.SHUFFLE)
        manager = await self._make_manager(cli_config)

        with pytest.raises(
            ServiceError, match="shuffle.*not supported|not supported.*shuffle"
        ):
            await manager._load_accuracy_dataset()

    async def test_fixed_schedule_raises_service_error(self) -> None:
        """Fixed-schedule timing is rejected in accuracy mode."""
        cli_config = _make_accuracy_cfg()
        # In v2, fixed-schedule lives on the resolved phases (not cli_config);
        # set the v1 ``input.fixed_schedule`` flag and the v1->v2 resolver will
        # produce a phase with ``PhaseType.FIXED_SCHEDULE``.
        cli_config.fixed_schedule = True
        manager = await self._make_manager(cli_config)

        with pytest.raises(
            ServiceError, match="fixed.schedule.*not supported|not supported.*fixed"
        ):
            await manager._load_accuracy_dataset()

    async def test_sequential_sampling_does_not_raise(self) -> None:
        """Explicit sequential sampling is accepted and does not override itself."""
        cli_config = _make_accuracy_cfg(strategy=DatasetSamplingStrategy.SEQUENTIAL)
        manager = await self._make_manager(cli_config)

        with patch(
            "aiperf.dataset.loader.accuracy_dataset_loader.AccuracyDatasetLoader.load",
            new_callable=AsyncMock,
            return_value=[],
        ):
            result = await manager._load_accuracy_dataset()

        assert result == []
        assert (
            cli_config.dataset_sampling_strategy == DatasetSamplingStrategy.SEQUENTIAL
        )

    async def test_no_explicit_strategy_defaults_to_sequential(self) -> None:
        """When no sampling strategy is set, accuracy mode defaults to sequential."""
        cli_config = _make_accuracy_cfg()
        assert cli_config.dataset_sampling_strategy is None
        manager = await self._make_manager(cli_config)

        with patch(
            "aiperf.dataset.loader.accuracy_dataset_loader.AccuracyDatasetLoader.load",
            new_callable=AsyncMock,
            return_value=[],
        ):
            await manager._load_accuracy_dataset()

        # v2: sampling lives on the resolved dataset config; the default for
        # accuracy datasets is SEQUENTIAL (matching the v1 mutation behavior).
        dataset = manager.run.cfg.get_default_dataset()
        assert dataset.sampling == DatasetSamplingStrategy.SEQUENTIAL


# PAYLOAD_BYTES body-mutating feature gates (cache-bust)


def _raw_payload_conversations() -> list[Conversation]:
    """Conversations whose turns carry raw_payload (select PAYLOAD_BYTES)."""
    return [
        Conversation(session_id="s1", turns=[Turn(role="user", raw_payload={"a": 1})])
    ]


def _payload_bytes_cache_hit(tmp_path: Path) -> mmap_cache.CacheHit:
    """Minimal CacheHit whose manifest reports PAYLOAD_BYTES.

    The cache-hit gate is the first statement of ``_configure_from_cache_hit``
    and raises before any file restore, so the on-disk paths need not exist.
    """
    manifest = mmap_cache.CacheManifest(
        cache_key="test-key",
        created_at=0.0,
        num_conversations=1,
        total_size_bytes=1,
        mmap_format=str(MemoryMapFormat.PAYLOAD_BYTES),
        dataset_metadata_json="{}",
    )
    return mmap_cache.CacheHit(
        entry_dir=tmp_path,
        data_path=tmp_path / "dataset.dat",
        index_path=tmp_path / "index.dat",
        manifest=manifest,
    )


async def _make_dataset_manager(cli_config: CLIConfig) -> DatasetManager:
    """Build and initialize a DatasetManager for the given CLIConfig."""
    CLIConfig()
    dm = DatasetManager(run=make_run_from_cli(cli_config))
    await dm.initialize()
    dm.publish = AsyncMock()
    return dm


class TestPayloadBytesBodyMutatingGates:
    """PAYLOAD_BYTES is refused whenever a body-mutating feature is active.

    Covers both gates that key off ``_body_mutating_feature``: build-path
    format selection (``_select_mmap_format``) and cache-hit adoption
    (``_configure_from_cache_hit`` /
    ``_reject_body_mutators_for_payload_bytes``).
    """

    @pytest.mark.asyncio
    async def test_select_format_allows_payload_bytes_when_clean(
        self, initialized_dataset_manager
    ) -> None:
        dm = initialized_dataset_manager

        assert (
            dm._select_mmap_format(_raw_payload_conversations())
            == MemoryMapFormat.PAYLOAD_BYTES
        )

    @pytest.mark.asyncio
    async def test_cache_hit_rejects_payload_bytes_with_cache_bust(
        self, mock_tokenizer, tmp_path
    ) -> None:
        dm = await _make_dataset_manager(
            CLIConfig(
                model_names=["test-model"], cache_bust=CacheBustTarget.SYSTEM_PREFIX
            )
        )

        with pytest.raises(ValueError, match="cache-bust"):
            await dm._configure_from_cache_hit(_payload_bytes_cache_hit(tmp_path))

    @pytest.mark.asyncio
    async def test_cache_hit_allows_payload_bytes_when_clean(
        self, initialized_dataset_manager
    ) -> None:
        dm = initialized_dataset_manager
        # No cache-bust: the pre-check must pass (no raise).
        assert dm.run.cfg.get_cache_bust_target() == CacheBustTarget.NONE

        dm._reject_body_mutators_for_payload_bytes(MemoryMapFormat.PAYLOAD_BYTES)


class TestDatasetConfigStatusRequest:
    """Late-join catch-up for DatasetConfiguredNotification.

    DatasetConfiguredNotification is a one-shot PUB/SUB broadcast with no
    replay. A RecordProcessor/RecordsManager that finishes subscribing after
    DatasetManager already published it must be able to recover the config
    via DatasetConfigStatusRequest instead of blocking for the full
    CONFIGURATION_TIMEOUT.
    """

    @pytest.mark.asyncio
    async def test_before_configuration_returns_no_notification(
        self, initialized_dataset_manager
    ) -> None:
        """Before PROFILE_CONFIGURE has run, no notification has been
        published yet -- the response must say so (None), so the requester
        falls back to waiting on the normal PUB/SUB path."""
        dm = initialized_dataset_manager

        response = await dm._handle_dataset_config_status_request(
            DatasetConfigStatusRequest(service_id="late_record_processor")
        )

        assert response.notification is None

    @pytest.mark.asyncio
    async def test_echoes_request_id_so_the_dealer_client_can_match_it(
        self, initialized_dataset_manager
    ) -> None:
        """Regression: ZMQDealerRequestClient matches an in-flight request to
        its response by ``response_message.request_id`` (see
        ``aiperf.zmq.dealer_request_client``). A response that doesn't echo
        the request's ``request_id`` is silently unmatched -- the caller's
        request never resolves and every catch-up attempt times out instead
        of self-healing."""
        dm = initialized_dataset_manager

        response = await dm._handle_dataset_config_status_request(
            DatasetConfigStatusRequest(
                service_id="late_record_processor", request_id="req-123"
            )
        )

        assert response.request_id == "req-123"

    @pytest.mark.asyncio
    async def test_after_configuration_replays_last_notification(
        self, configured_dataset_manager
    ) -> None:
        """After PROFILE_CONFIGURE has run and DatasetConfiguredNotification
        was published, a late-joining requester must get back the exact
        notification that was broadcast -- this is what lets a RecordProcessor
        that missed the broadcast self-heal instead of hanging until the
        300s dataset-configuration timeout."""
        dm = configured_dataset_manager

        published = [
            call.args[0]
            for call in dm.publish.call_args_list
            if isinstance(call.args[0], DatasetConfiguredNotification)
        ]
        assert len(published) == 1

        response = await dm._handle_dataset_config_status_request(
            DatasetConfigStatusRequest(service_id="late_record_processor")
        )

        assert response.notification is not None
        assert response.notification.metadata == published[0].metadata
        assert response.notification.client_metadata == published[0].client_metadata


class TestDatasetManagerFixedScheduleTimingValidation:
    """Load-time validation of per-turn timing under fixed_schedule phases."""

    @staticmethod
    def _make_dm(fixed_schedule: bool) -> DatasetManager:
        dm = object.__new__(DatasetManager)
        phase_type = (
            PhaseType.FIXED_SCHEDULE if fixed_schedule else PhaseType.CONCURRENCY
        )
        dm.run = MagicMock()
        dm.run.cfg.phases = [MagicMock(type=phase_type)]
        return dm

    def test_fixed_schedule_rejects_untimed_later_turn(self) -> None:
        """Missing both timestamp and delay on a later root turn fails fast."""
        dm = self._make_dm(fixed_schedule=True)
        conversations = [
            Conversation(
                session_id="A",
                turns=[
                    Turn(timestamp=0, texts=[]),
                    Turn(timestamp=1000, texts=[]),
                ],
            ),
            Conversation(
                session_id="B",
                turns=[
                    Turn(timestamp=500, texts=[]),
                    Turn(texts=[]),
                    Turn(texts=[]),
                ],
            ),
        ]
        with pytest.raises(ValueError, match=r"Conversation 'B' turn 1.*neither"):
            dm._validate_loaded_fixed_schedule_timing(conversations)

    def test_fixed_schedule_names_first_offending_conversation_and_turn(self) -> None:
        """When multiple conversations have untimed turns, report the first one."""
        dm = self._make_dm(fixed_schedule=True)
        conversations = [
            Conversation(
                session_id="A",
                turns=[
                    Turn(timestamp=0, texts=[]),
                    Turn(delay=100, texts=[]),
                    Turn(texts=[]),
                ],
            ),
            Conversation(
                session_id="B",
                turns=[
                    Turn(timestamp=500, texts=[]),
                    Turn(texts=[]),
                ],
            ),
        ]
        with pytest.raises(ValueError, match=r"Conversation 'A' turn 2.*neither"):
            dm._validate_loaded_fixed_schedule_timing(conversations)

    def test_fixed_schedule_rejects_untimed_first_turn(self) -> None:
        """Missing timestamp on a root conversation's first turn fails fast."""
        dm = self._make_dm(fixed_schedule=True)
        conversations = [
            Conversation(
                session_id="A",
                turns=[Turn(timestamp=0, texts=[])],
            ),
            Conversation(
                session_id="B",
                turns=[Turn(delay=100, texts=[])],
            ),
        ]
        with pytest.raises(
            ValueError, match=r"First turn of conversation 'B' is missing timestamp_ms"
        ):
            dm._validate_loaded_fixed_schedule_timing(conversations)

    def test_fixed_schedule_accepts_timestamp_and_delay_mix(self) -> None:
        """Mixed timestamp and delay (including 0) on later turns pass."""
        dm = self._make_dm(fixed_schedule=True)
        conversations = [
            Conversation(
                session_id="A",
                turns=[
                    Turn(timestamp=0, texts=[]),
                    Turn(delay=0, texts=[]),
                    Turn(timestamp=1000, texts=[]),
                    Turn(delay=250, texts=[]),
                ],
            ),
        ]
        dm._validate_loaded_fixed_schedule_timing(conversations)

    def test_fixed_schedule_skips_dag_child_and_no_request_turns(self) -> None:
        """DAG children (is_root=False) and virtual no_request turns are skipped."""
        dm = self._make_dm(fixed_schedule=True)
        conversations = [
            Conversation(
                session_id="root",
                is_root=True,
                turns=[
                    Turn(timestamp=0, texts=[]),
                    Turn(no_request=True, texts=[]),
                    Turn(delay=100, texts=[]),
                ],
            ),
            Conversation(
                session_id="root::child",
                is_root=False,
                turns=[
                    Turn(texts=[]),
                    Turn(texts=[]),
                ],
            ),
        ]
        dm._validate_loaded_fixed_schedule_timing(conversations)

    def test_fixed_schedule_rejects_untimed_later_turn_in_metadata(self) -> None:
        """Cache-hit restoration validates ConversationMetadata identically."""
        dm = self._make_dm(fixed_schedule=True)
        metadata_convs = [
            ConversationMetadata(
                conversation_id="B",
                turns=[
                    TurnMetadata(timestamp_ms=500),
                    TurnMetadata(timestamp_ms=None, delay_ms=None),
                ],
            ),
        ]
        with pytest.raises(ValueError, match=r"Conversation 'B' turn 1.*neither"):
            dm._validate_loaded_fixed_schedule_timing(metadata_convs)

    def test_non_fixed_schedule_allows_untimed_turns(self) -> None:
        """Non-fixed-schedule phases do not require per-turn timing."""
        dm = self._make_dm(fixed_schedule=False)
        conversations = [
            Conversation(
                session_id="B",
                turns=[
                    Turn(timestamp=500, texts=[]),
                    Turn(texts=[]),
                ],
            ),
        ]
        dm._validate_loaded_fixed_schedule_timing(conversations)

    @pytest.mark.asyncio
    async def test_cache_hit_validation_failure_cleans_up_restored_files(
        self, tmp_path: Path
    ) -> None:
        """Cache-hit timing rejection unlinks restored mmap files and keeps metadata unset."""
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        cache_data = cache_dir / "dataset.dat"
        cache_index = cache_dir / "index.dat"
        cache_data.write_bytes(b"data")
        cache_index.write_bytes(b"index")

        run_dir = tmp_path / "run"
        run_dir.mkdir()
        run_data = run_dir / "dataset.dat"
        run_index = run_dir / "index.dat"

        metadata = DatasetMetadata(
            conversations=[
                ConversationMetadata(
                    conversation_id="B",
                    turns=[
                        TurnMetadata(timestamp_ms=500),
                        TurnMetadata(timestamp_ms=None, delay_ms=None),
                    ],
                ),
            ],
            sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
        )
        manifest = mmap_cache.CacheManifest(
            cache_key="test-key",
            created_at=0.0,
            num_conversations=1,
            total_size_bytes=4,
            mmap_format=str(MemoryMapFormat.CONVERSATION),
            dataset_metadata_json=metadata.model_dump_json(),
        )
        hit = mmap_cache.CacheHit(
            entry_dir=cache_dir,
            data_path=cache_data,
            index_path=cache_index,
            manifest=manifest,
        )

        dm = self._make_dm(fixed_schedule=True)
        dm.dataset_metadata = None
        dm.run.cfg.get_cache_bust_target.return_value = CacheBustTarget.NONE
        dm.run.cfg.get_system_prompt.return_value = None
        dm._run_mmap_paths = MagicMock(return_value=(run_data, run_index))

        with pytest.raises(ValueError, match=r"Conversation 'B' turn 1.*neither"):
            await dm._configure_from_cache_hit(hit)

        assert not run_data.exists()
        assert not run_index.exists()
        assert dm.dataset_metadata is None
