# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import contextlib
import gc
import tempfile
import time
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import aiofiles
import aiohttp
import orjson
from PIL import Image as PILImage

from aiperf.common.base_component_service import BaseComponentService
from aiperf.common.control_structs import Command
from aiperf.common.enums import (
    CacheBustTarget,
    CommAddress,
    CommandType,
    ConversationContextMode,
    ImageFormat,
    MemoryMapFormat,
    MessageType,
)
from aiperf.common.environment import Environment
from aiperf.common.exceptions import MemoryMapSerializationError
from aiperf.common.glibc_malloc import trim_heap
from aiperf.common.hooks import on_command, on_request, on_stop
from aiperf.common.messages import (
    ConversationRequestMessage,
    ConversationResponseMessage,
    ConversationTurnRequestMessage,
    ConversationTurnResponseMessage,
    DatasetConfigStatusRequest,
    DatasetConfigStatusResponse,
    DatasetConfigurationFailedNotification,
    DatasetConfiguredNotification,
)
from aiperf.common.mixins import ReplyClientMixin
from aiperf.common.models import (
    Conversation,
    ConversationMetadata,
    DatasetClientMetadata,
    DatasetMetadata,
    InputsFile,
    ModelEndpointInfo,
    SessionPayloads,
    Turn,
)
from aiperf.common.models.dataset_models import (
    validate_fixed_schedule_conversation_timing,
)
from aiperf.common.tokenizer import Tokenizer
from aiperf.config.artifacts import OutputDefaults
from aiperf.config.dataset import FileDataset, PublicDataset
from aiperf.dataset import mmap_cache
from aiperf.dataset.json_stream import iter_json_bytes
from aiperf.dataset.memory_map_utils import turn_from_payload_turn
from aiperf.dataset.utils import encode_image, normalize_image_format
from aiperf.plugin import plugins
from aiperf.plugin.enums import (
    ComposerType,
    CustomDatasetType,
    DatasetBackingStoreType,
    PhaseType,
    PluginType,
    ServiceRunType,
)
from aiperf.transports.aiohttp_client import create_tcp_connector
from aiperf.transports.http_defaults import AioHttpDefaults

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun
    from aiperf.dataset.protocols import (
        DatasetBackingStoreProtocol,
        DatasetClientStoreProtocol,
    )
    from aiperf.plugin.schema.schemas import EndpointMetadata


def _dataset_generation_of(client_metadata: DatasetClientMetadata) -> str | None:
    """Derive a stable identity for the dataset a client metadata describes.

    Worker pods compare this against the generation of the files they already
    downloaded to decide whether a re-download is needed, so it must change
    whenever the dataset is rebuilt. The mmap run directory name carries the
    benchmark id and is created fresh per build, which is exactly that.

    Example:
        >>> _dataset_generation_of(meta)  # data_file_path=/aiperf/datasets/aiperf_mmap_bench-7f2a/dataset.dat
        'aiperf_mmap_bench-7f2a'

    Returns None for client stores that expose no file layout.
    """
    data_file_path = getattr(client_metadata, "data_file_path", None)
    if data_file_path is None:
        return None
    return Path(data_file_path).parent.name


class DatasetManager(ReplyClientMixin, BaseComponentService):
    """Manages dataset generation/acquisition and provides mmap access for workers.

    Primary responsibilities:
    - Generate synthetic prompts or load datasets from files/public sources
    - Write conversations to memory-mapped files via backing store
    - Publish DatasetConfiguredNotification with mmap paths for worker access

    Workers access conversations directly via mmap (zero-copy), eliminating the
    need for ZMQ request-response communication with DatasetManager at runtime.
    """

    def __init__(
        self,
        run: BenchmarkRun,
        service_id: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            run=run,
            service_id=service_id,
            reply_client_address=CommAddress.DATASET_MANAGER_PROXY_BACKEND,
            reply_client_bind=False,
            **kwargs,
        )
        self.tokenizer: Tokenizer | None = None
        self.dataset: dict[
            str, Conversation
        ] = {}  # conversation ID -> Conversation mapping
        self.dataset_metadata: DatasetMetadata | None = None
        self._conversation_ids_cache: list[str] = []
        self.dataset_configured = asyncio.Event()

        # In Kubernetes mode, use compress_only to stream directly to compressed files.
        # This avoids creating large uncompressed files on the control plane.
        # WorkerPodManagers will download compressed files and decompress locally.
        # KUBERNETES is an optional service-run plugin, so probe via getattr.
        self._compress_only = self._is_kubernetes_run()

        # The backing store is created in _configure_dataset once the mmap
        # format (CONVERSATION vs PAYLOAD_BYTES) is known, or in
        # _configure_from_cache_hit when adopting cached files.
        self._backing_store: DatasetBackingStoreProtocol | None = None
        self._dataset_client: DatasetClientStoreProtocol | None = None
        self._default_context_mode: ConversationContextMode | None = None
        # The CustomDatasetComposer's resolved dataset type (set on adoption),
        # used by the inputs.json skip decision for weka/raw/payload loaders.
        self._detected_dataset_type: CustomDatasetType | None = None
        # Whether every turn carried a source-loaded raw_payload BEFORE
        # _preformat_payloads ran. Persisted in the cache manifest so a HIT
        # restores the same distinction (source-loaded vs synthesized payloads).
        self._all_turns_source_loaded_payloads: bool = False
        # Cache key for the current run; None on synthetic-only / accuracy /
        # cache-disabled. On MISS we keep the key so the post-run populate
        # writes under the same key the lookup would have used.
        self._cache_key_for_run: str | None = None
        self._cache_hit_used: bool = False
        self._dataset_rebroadcast_task: asyncio.Task[None] | None = None
        # Last DatasetConfiguredNotification published this run, if any.
        # DatasetConfiguredNotification is a one-shot PUB/SUB broadcast with
        # no replay; a subscriber that finishes subscribing after it was
        # published never receives it. Cached here so DATASET_CONFIG_STATUS_REQUEST
        # (sent by a RecordProcessor/RecordsManager that hasn't seen the
        # notification yet) can hand back the already-published config
        # instead of the requester blocking until CONFIGURATION_TIMEOUT.
        self._last_dataset_configured_notification: (
            DatasetConfiguredNotification | None
        ) = None

    def _is_kubernetes_run(self) -> bool:
        """Return whether the optional KUBERNETES service-run plugin is active."""
        kubernetes_run_type = getattr(ServiceRunType, "KUBERNETES", None)
        return (
            kubernetes_run_type is not None
            and self.run.cfg.runtime.service_run_type == kubernetes_run_type
        )

    @on_command(CommandType.PROFILE_CONFIGURE)
    async def _profile_configure_command(self, message: Command) -> None:
        """Configure the dataset.

        Wraps the entire configuration sequence so that any failure (synthetic
        prompt generation, custom dataset loading, mmap finalization, etc.) is
        broadcast as DatasetConfigurationFailedNotification before the
        exception propagates back to the command-handler. Without this fan-out,
        TimingManager's _profile_configure_command would block on its 300s
        dataset_configured_event timeout while the SystemController has already
        observed the CommandErr and is trying to shut down.
        """
        try:
            await self._do_profile_configure(message)
        except Exception as e:
            self.exception(f"Dataset configuration failed: {e!r}")
            try:
                await self.publish(
                    DatasetConfigurationFailedNotification(
                        service_id=self.service_id,
                        error=f"{type(e).__name__}: {e}",
                    )
                )
            except Exception as publish_exc:
                self.exception(
                    f"Failed to publish DatasetConfigurationFailedNotification: {publish_exc!r}"
                )
            raise

    async def _do_profile_configure(self, message: Command) -> None:
        """Inner implementation of PROFILE_CONFIGURE handling.

        Fast path: cache HIT — restore mmap files and return.

        Slow path: cache MISS — acquire an exclusive per-key flock so
        concurrent processes targeting the same key share one tokenize +
        populate cycle. Re-check the cache under the lock so a waiter that
        wakes after the winner populates uses the cached entry instead of
        repeating the work.
        """
        # Offload to a thread: computing the key hashes the entire input file
        # (or walks the whole input dir), which for the multi-GB traces this
        # cache targets would block the DatasetManager event loop -- and its
        # heartbeat/command handlers -- for the full hash. Mirrors the populate/
        # restore paths, which are already offloaded.
        cache_hit = await asyncio.to_thread(self._try_cache_lookup)
        if cache_hit is not None:
            self.info(
                f"Memory-mapped dataset cache HIT (key={cache_hit.manifest.cache_key}); "
                "skipping tokenizer + composer."
            )
            await self._configure_from_cache_hit(cache_hit)
            if self._cache_hit_used:
                await self._configure_dataset_client_and_free_memory()
                return

        # When a cache key was computed, serialize the populate path with a
        # file lock so concurrent jobs don't all repeat the expensive tokenize.
        # nullcontext when caching is disabled or no key.
        lock_ctx: contextlib.AbstractAsyncContextManager[Any]
        if self._cache_key_for_run is not None:
            lock_ctx = mmap_cache.acquire_cache_lock(self._cache_key_for_run)
        else:
            lock_ctx = contextlib.nullcontext()

        async with lock_ctx:
            await self._configure_dataset_locked()

    async def _configure_dataset_locked(self) -> None:
        """Prepare the dataset without repeated cyclic scans of the live graph."""
        # GC can run on the event-loop thread even when a composer is offloaded.
        # Reference counting still releases temporaries during this bounded phase.
        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            await self._prepare_dataset()
        finally:
            if gc_enabled:
                gc.enable()

    async def _prepare_dataset(self) -> None:
        """Run the cache-miss configure pipeline under the populate lock.

        Re-checks the cache (a concurrent process may have populated it while
        we were blocked on the lock acquire), then drives tokenizer configure +
        dataset configure + inputs.json + client init, and finally writes the
        result into the cache on the way out.
        """
        if self._cache_key_for_run is not None:
            hit_under_lock = await asyncio.to_thread(self._lookup_under_lock)
            if hit_under_lock is not None:
                self.info(
                    f"Memory-mapped dataset cache HIT under lock "
                    f"(key={hit_under_lock.manifest.cache_key}); "
                    "another process populated while we waited."
                )
                await self._configure_from_cache_hit(hit_under_lock)
                if self._cache_hit_used:
                    await self._configure_dataset_client_and_free_memory()
                    return

        endpoint_meta: EndpointMetadata = plugins.get_endpoint_metadata(
            self.run.cfg.endpoint.type
        )
        if endpoint_meta.tokenizes_input:
            self.info("Configuring tokenizer(s) for dataset manager")
            begin = time.perf_counter()
            await self._configure_tokenizer()
            duration = time.perf_counter() - begin
            self.info(lambda: f"Tokenizer(s) configured in {duration:.2f} seconds")
        else:
            self.info(
                "Tokenization is disabled for this endpoint, skipping tokenizer configuration"
            )

        self.info(lambda: f"Configuring dataset for {self.service_id}")
        begin = time.perf_counter()
        await self._configure_dataset()
        if self._should_skip_inputs_json():
            self.info("Skipping inputs.json generation")
        else:
            await self._generate_inputs_json_file()
        await self._configure_dataset_client_and_free_memory()

        if self._cache_key_for_run is not None:
            await asyncio.to_thread(self._populate_cache_after_run)

        duration = time.perf_counter() - begin
        self.info(lambda: f"Dataset configured in {duration:.2f} seconds")

    def _should_skip_inputs_json(self) -> bool:
        """Whether to skip inputs.json generation for the active dataset.

        Skipped for trace / verbatim / weka datasets -- mooncake (all modes),
        sagemaker, burst_gpt, bailian, raw_payload, inputs_json, and weka -- whose
        per-turn payloads are verbatim or synthesized at runtime and would be
        huge (and for weka, meaningless) in inputs.json. Uses the loader's
        DETECTED type so auto-detected traces (e.g. a bare BurstGPT CSV) are
        skipped too. Most formats share the mmap cache predicate
        (``mmap_cache.is_trace_or_verbatim_dataset``), but Baseten is a
        deliberate skip-only special case: its large recorded prompts make
        ``inputs.json`` prohibitively expensive, while it remains outside the
        mmap cache. The cache gate keys off the pre-load CONFIG type, so other
        explicitly-typed traces are cached and skipped while auto-detected
        traces are skipped-but-uncached (a re-tokenize perf miss, never a
        correctness issue).
        """
        default_dataset = self.run.cfg.get_default_dataset()
        public_dataset = (
            str(default_dataset.dataset)
            if isinstance(default_dataset, PublicDataset)
            else None
        )
        return (
            self._detected_dataset_type == CustomDatasetType.BASETEN_TRACE
            or mmap_cache.is_trace_or_verbatim_dataset(
                self._detected_dataset_type, public_dataset
            )
        )

    def _lookup_under_lock(self) -> mmap_cache.CacheHit | None:
        """Re-check the cache for a HIT after the populate lock is held."""
        assert self._cache_key_for_run is not None
        try:
            return mmap_cache.lookup(
                self._cache_key_for_run, compressed=self._compress_only
            )
        except (OSError, ValueError) as e:
            self.warning(f"Cache re-lookup under lock failed: {e!r}")
            return None

    async def _configure_dataset_client_and_free_memory(self) -> None:
        """Configure the dataset client for serving fallback requests, then free memory."""
        conversation_count = len(self.dataset)

        if not self._compress_only:
            client_metadata = self._backing_store.get_client_metadata()
            ClientStoreClass = plugins.get_class(
                PluginType.DATASET_CLIENT_STORE, client_metadata.client_type
            )
            self._dataset_client = ClientStoreClass(client_metadata=client_metadata)
            await self._dataset_client.initialize()

        self.dataset_configured.set()

        # Reassign to new empty containers (not .clear()) to release object references,
        # then run gc.collect() twice to ensure circular references are cleaned up.
        self.dataset = {}
        self._conversation_ids_cache = []
        gc.collect()
        gc.collect()
        # The freed conversations leave gigabytes of empty arena behind
        # (11.5 GB anon after a 9,843-conversation cache build); hand it back.
        # malloc_trim holds the main arena lock throughout, so the thread does
        # not stop allocations on the loop from waiting (~0.2 s per 2.4 GB).
        # That is harmless here: this runs inside PROFILE_CONFIGURE, which the
        # controller waits on before PROFILE_START, so no credit is in flight.
        await asyncio.to_thread(trim_heap)

        if self._compress_only:
            self.info(
                f"Kubernetes mode: skipped local client, freed {conversation_count} "
                "conversations from memory (workers handle all requests)"
            )
        else:
            self.info(
                f"Dataset client initialized and freed {conversation_count} "
                "conversations from memory"
            )

    async def _configure_tokenizer(self) -> None:
        """Configure the tokenizer for the dataset manager."""
        model_name = self.run.cfg.get_model_names()[0]
        tokenizer_config = self.run.cfg.tokenizer
        tokenizer_name = tokenizer_config.get_tokenizer_name_for_model(model_name)

        # Let exceptions propagate - controller_utils will display the error panel
        self.tokenizer = await asyncio.to_thread(
            Tokenizer.from_pretrained,
            tokenizer_name,
            trust_remote_code=tokenizer_config.trust_remote_code,
            revision=tokenizer_config.revision,
            resolve_alias=tokenizer_config.should_resolve_alias,
        )

    async def _convert_media_urls_to_inline(
        self, conversations: list[Conversation] | None = None
    ) -> None:
        """Download HTTP(S) image URLs and replace them with base64 data URLs.

        Collects unique URLs across all conversations/turns, downloads each once,
        and replaces all occurrences in-place. This is needed for endpoints that
        require inline media (e.g., NIM Image Retrieval).
        """
        url_to_locations: dict[str, list[tuple[list[str], int]]] = {}

        for conversation in (
            conversations if conversations is not None else self.dataset.values()
        ):
            for turn in conversation.turns:
                for image in turn.images:
                    for i, content in enumerate(image.contents):
                        parsed = urlparse(content)
                        if parsed.scheme in ("http", "https") and parsed.netloc:
                            url_to_locations.setdefault(content, []).append(
                                (image.contents, i)
                            )

        if not url_to_locations:
            return

        dataset_env = Environment.DATASET
        timeout = aiohttp.ClientTimeout(total=dataset_env.MEDIA_DOWNLOAD_TIMEOUT)
        max_concurrency = dataset_env.MEDIA_DOWNLOAD_MAX_CONCURRENCY

        self.info(
            f"Downloading {len(url_to_locations)} unique media URL(s) "
            f"for inline encoding (concurrency={max_concurrency})"
        )

        semaphore = asyncio.Semaphore(max_concurrency)
        url_to_data_url: dict[str, str] = {}

        async def _download_and_encode(
            session: aiohttp.ClientSession, url: str
        ) -> None:
            async with semaphore:
                async with session.get(url, timeout=timeout) as resp:
                    if resp.status != 200:
                        raise RuntimeError(
                            f"Failed to download media URL '{url}': HTTP {resp.status}"
                        )
                    data = await resp.read()

                def _decode_and_encode() -> str:
                    img = PILImage.open(BytesIO(data))
                    normalize_image_format(img)
                    if img.format is None:
                        raise RuntimeError(
                            f"Failed to determine image format for URL '{url}'"
                        )
                    if img.format.upper() not in list(ImageFormat):
                        raise RuntimeError(
                            f"'{img.format}' from URL '{url}' is not a supported "
                            f"image format: {', '.join(ImageFormat)}"
                        )
                    return (
                        f"data:image/{img.format.lower()};base64,"
                        f"{encode_image(img, img.format)}"
                    )

                url_to_data_url[url] = await asyncio.to_thread(_decode_and_encode)

        connector = create_tcp_connector()
        async with aiohttp.ClientSession(
            connector=connector,
            trust_env=AioHttpDefaults.TRUST_ENV,
        ) as session:
            await asyncio.gather(
                *[_download_and_encode(session, url) for url in url_to_locations]
            )

        for url, locations in url_to_locations.items():
            data_url = url_to_data_url[url]
            for contents_list, index in locations:
                contents_list[index] = data_url

        self.info("Media URL download and inline encoding complete")

    def _generate_input_payloads(
        self,
        model_endpoint: ModelEndpointInfo,
    ) -> InputsFile:
        """Generate input payloads from the dataset for use in the inputs.json file.

        Datasets that natively carry verbatim ``Turn.raw_payload`` (raw_payload,
        inputs_json, mooncake-trace payload mode) are exported VERBATIM, never
        re-run through the endpoint formatter. Datasets without raw payloads are
        formatted via ``format_conversation_payloads``. A single conversation
        mixing raw and non-raw turns is rejected (all-or-none per conversation).
        """
        inputs = InputsFile()
        session_payloads_map: dict[str, list] = {}

        has_raw_payloads = any(
            turn.raw_payload is not None
            for conv in self.dataset.values()
            for turn in conv.turns
        )

        if has_raw_payloads:
            for conversation in self.dataset.values():
                raw_flags = [
                    turn.raw_payload is not None for turn in conversation.turns
                ]
                if any(raw_flags) and not all(raw_flags):
                    raw_indexes = [i for i, r in enumerate(raw_flags) if r]
                    missing_indexes = [i for i, r in enumerate(raw_flags) if not r]
                    raise ValueError(
                        f"conversation '{conversation.session_id}' has mixed "
                        f"raw_payload state: turns {raw_indexes} have "
                        f"raw_payload, turns {missing_indexes} do not; "
                        "raw_payload must be all-or-none per conversation"
                    )
            for conversation in self.dataset.values():
                payloads = [
                    turn.raw_payload
                    for turn in conversation.turns
                    if turn.raw_payload is not None
                ]
                if payloads:
                    session_payloads_map[conversation.session_id] = payloads
        else:
            from aiperf.dataset.payload_formatting import format_conversation_payloads

            for session_id, _turn_idx, payload in format_conversation_payloads(
                self.dataset.values(), model_endpoint
            ):
                if session_id not in session_payloads_map:
                    session_payloads_map[session_id] = []
                session_payloads_map[session_id].append(payload)

        for session_id, payloads in session_payloads_map.items():
            inputs.data.append(
                SessionPayloads(session_id=session_id, payloads=payloads)
            )
        return inputs

    async def _generate_inputs_json_file(self) -> None:
        """Generate inputs.json file in the artifact directory."""
        file_path = self.run.cfg.artifacts.dir / OutputDefaults.INPUTS_JSON_FILE
        temp_file_path = file_path.with_suffix(".tmp")
        self.info(f"Generating inputs.json file at {file_path.resolve()}")

        try:
            start_time = time.perf_counter()
            await asyncio.to_thread(file_path.parent.mkdir, parents=True, exist_ok=True)

            model_endpoint = ModelEndpointInfo.from_run(self.run)

            inputs = await asyncio.to_thread(
                self._generate_input_payloads, model_endpoint
            )
            data = {
                "data": (
                    session.model_dump(exclude_none=True, mode="json")
                    for session in inputs.data
                )
            }
            async with aiofiles.open(temp_file_path, "wb") as f:
                async for chunk in iter_json_bytes(data, pretty=True):
                    await f.write(chunk)
            temp_file_path.replace(file_path)

            duration = time.perf_counter() - start_time
            self.info(f"inputs.json file generated in {duration:.2f} seconds")

        except OSError as e:
            self.exception(
                f"Error generating inputs.json file at {file_path.resolve()}: {e!r}"
            )
            # NOTE: We don't raise an error here for OS related errors like writing to a file,
            # as this won't affect the benchmark execution.
        except Exception as e:
            # This is a fatal error, as later in the benchmark, errors will occur while trying to convert the payloads
            # on the worker side.
            self.exception(
                f"Error generating inputs.json file at {file_path.resolve()}: {e!r}"
            )
            raise
        finally:
            if temp_file_path.exists():
                temp_file_path.unlink()

    async def _load_public_dataset(
        self,
    ) -> tuple[
        list[Conversation], ConversationContextMode | None, CustomDatasetType | None
    ]:
        ComposerClass = plugins.get_class(
            PluginType.DATASET_COMPOSER, ComposerType.PUBLIC
        )
        try:
            composer = await asyncio.to_thread(
                ComposerClass, run=self.run, tokenizer=self.tokenizer
            )
            if self.stop_requested:
                raise asyncio.CancelledError
            conversations = await composer.create_dataset_async()
        except Exception as error:
            if self.stop_requested:
                raise asyncio.CancelledError from error
            raise
        if self.stop_requested:
            raise asyncio.CancelledError
        return conversations, composer.get_default_context_mode(), None

    async def _load_composed_dataset(
        self, composer_type: ComposerType
    ) -> tuple[
        list[Conversation], ConversationContextMode | None, CustomDatasetType | None
    ]:
        """Compose off-loop without adopting results or format metadata."""

        def compose() -> tuple[
            list[Conversation], ConversationContextMode | None, CustomDatasetType | None
        ]:
            ComposerClass = plugins.get_class(
                PluginType.DATASET_COMPOSER, composer_type
            )
            composer = ComposerClass(run=self.run, tokenizer=self.tokenizer)
            conversations = composer.create_dataset()
            return (
                conversations,
                composer.get_default_context_mode(),
                getattr(composer, "detected_dataset_type", None),
            )

        # Constructors also tokenize/generate prompts. Keep the whole composer
        # in one thread; cancellation must not let it mutate manager state later.
        try:
            conversations, context_mode, detected_type = await asyncio.to_thread(
                compose
            )
        except Exception as error:
            if self.stop_requested:
                raise asyncio.CancelledError from error
            raise
        if self.stop_requested:
            raise asyncio.CancelledError
        return conversations, context_mode, detected_type

    def _is_rankings_endpoint(self, endpoint_type: str) -> bool:
        return "rankings" in endpoint_type.lower()

    async def _load_synthetic_dataset(
        self,
    ) -> tuple[
        list[Conversation], ConversationContextMode | None, CustomDatasetType | None
    ]:
        endpoint_type = self.run.cfg.endpoint.type

        if self._is_rankings_endpoint(endpoint_type):
            composer_type = ComposerType.SYNTHETIC_RANKINGS
        else:
            composer_type = ComposerType.SYNTHETIC

        return await self._load_composed_dataset(composer_type)

    async def _load_accuracy_dataset(self) -> list[Conversation]:
        from aiperf.dataset.loader.accuracy_dataset_loader import AccuracyDatasetLoader

        if any(p.type == PhaseType.FIXED_SCHEDULE for p in self.run.cfg.phases):
            raise self._service_error(
                "Accuracy mode requires sequential request order; "
                "fixed-schedule timing is not supported in accuracy mode."
            )

        # Accuracy mode requires sequential sampling on the active dataset.
        # The sampling strategy is set explicitly on the dataset config (no
        # silent coercion); surface a clear error if the user picked something
        # else.
        from aiperf.plugin.enums import DatasetSamplingStrategy

        dataset = self.run.cfg.get_default_dataset()
        sampling = getattr(dataset, "sampling", None)
        if sampling is not None and sampling != DatasetSamplingStrategy.SEQUENTIAL:
            raise self._service_error(
                f"Accuracy mode requires sequential request order; "
                f"'{sampling}' sampling is not supported. "
                f"Set the dataset's sampling strategy to 'sequential'."
            )

        loader = AccuracyDatasetLoader(run=self.run)
        try:
            conversations = await loader.load()
        except Exception as error:
            if self.stop_requested:
                raise asyncio.CancelledError from error
            raise
        if self.stop_requested:
            raise asyncio.CancelledError
        return conversations

    def _preformat_payloads(self, conversations: list[Conversation]) -> None:
        """Pre-format API request payloads and store them on each turn.

        Must run after all content mutations (media rewriting, etc.) so the
        serialized payloads reflect final turn content. Only preformats when
        every conversation is eligible: single-turn, or multi-turn with
        self-contained turns (MESSAGE_ARRAY_WITH_RESPONSES where each turn
        carries a complete message array).

        DELTAS_WITH_RESPONSES is NOT safe for preformatting because each turn
        is a delta — the worker accumulates prior turns at runtime.

        Conversations that already carry raw_payload on ALL turns are skipped.
        If ANY conversation cannot be preformatted, the entire batch is skipped
        to avoid mixed raw_payload state (which forces the CONVERSATION mmap path).
        """
        from aiperf.dataset.payload_formatting import format_conversation_payloads

        # Cache-bust dispatch (worker `_process_credit_with_session`) mutates
        # session_message / raw_messages per credit; the PAYLOAD_BYTES fast path
        # early-returns before that dispatch, sending pre-encoded mmap bytes to
        # the wire verbatim. Pre-formatting under cache-bust would silently
        # no-op the marker injection. Bail to the structured-turns path whenever
        # cache-bust is enabled.
        if self.run.cfg.get_cache_bust_target() != CacheBustTarget.NONE:
            return

        # Synthesizing raw_payload for structured conversations promotes them to
        # the PAYLOAD_BYTES mmap fast path, which discards the structured prompt
        # and therefore drops input-tokenization metrics (input_sequence_length,
        # image counts). Off by default so synthetic/structured datasets keep the
        # CONVERSATION path and those metrics are computed; opt in for throughput
        # when input metrics aren't needed. Datasets that NATIVELY ship raw_payload
        # are untouched here (they already carry it) and still select PAYLOAD_BYTES.
        if not Environment.DATASET.PREFORMAT_PAYLOADS:
            return

        needs_formatting = False
        for conv in conversations:
            if all(t.raw_payload is not None for t in conv.turns):
                continue
            needs_formatting = True
            is_single_turn = len(conv.turns) == 1
            is_self_contained = (
                conv.context_mode
                == ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES
            )
            if not (is_single_turn or is_self_contained):
                return

        if not needs_formatting:
            return

        model_endpoint = ModelEndpointInfo.from_run(self.run)

        turn_lookup: dict[tuple[str, int], Any] = {}
        for conversation in conversations:
            for i, turn in enumerate(conversation.turns):
                turn_lookup[(conversation.session_id, i)] = turn

        try:
            count = 0
            for session_id, turn_idx, payload in format_conversation_payloads(
                conversations, model_endpoint
            ):
                turn_lookup[(session_id, turn_idx)].raw_payload = payload
                count += 1
        except NotImplementedError:
            self.info(
                "Skipping payload pre-formatting "
                "(endpoint does not support format_payload)"
            )
            return

        self.info(f"Pre-formatted {count} payloads for payload mmap fast path")

    def _body_mutating_feature(self) -> str | None:
        """Name of the active body-mutating feature, or None.

        Both PAYLOAD_BYTES gates (build-path format selection and cache-hit
        adoption) key off this: the mmap cache key deliberately excludes
        cache-bust settings, so the cache-hit gate cannot be skipped (a
        feature-free run's PAYLOAD_BYTES entry is a valid hit for a
        feature-enabled run).
        """
        if self.run.cfg.get_cache_bust_target() != CacheBustTarget.NONE:
            return "cache-bust"
        return None

    def _reject_body_mutators_for_payload_bytes(
        self, mmap_format: MemoryMapFormat | str
    ) -> None:
        """Refuse a cached PAYLOAD_BYTES dataset when a body-mutator is active.

        The mmap cache key excludes cache-bust settings, so a PAYLOAD_BYTES
        entry built by a feature-free run is a valid hit for a feature-enabled
        run. Guard cache-hit adoption at both call sites.
        """
        if MemoryMapFormat(mmap_format) != MemoryMapFormat.PAYLOAD_BYTES:
            return
        feature = self._body_mutating_feature()
        if feature is not None:
            raise ValueError(
                f"{feature} is incompatible with this cached PAYLOAD_BYTES "
                "dataset (the cache key excludes cache-bust settings, "
                "so this entry was built by a feature-free run). Clear the "
                "dataset cache directory."
            )

    def _reject_system_prompt_for_raw_payload(self, has_raw_payload: bool) -> None:
        """Refuse a verbatim system prompt when the dataset authors its own payloads.

        ``inference_client`` ships ``Turn.raw_payload`` verbatim and never calls
        ``format_payload``, which is the only place a conversation-level
        ``system_message`` becomes wire bytes. The prompt would therefore be
        composed, stored, and silently never sent -- measuring prefix-cache hit
        rate and TTFT against a system prompt the server never saw.

        Two call sites compute ``has_raw_payload`` from what they have:

        - The cache-miss path passes ``any(turn.raw_payload)`` over the loaded
          conversations. ``any`` rather than ``all``: a dataset where only some
          conversations carry ``raw_payload`` falls back to the CONVERSATION
          mmap format and never reaches ``_select_mmap_format``'s
          PAYLOAD_BYTES guard, but its raw turns are still dispatched verbatim.
          Must run BEFORE ``_preformat_payloads`` -- payloads synthesized there
          go through ``format_payload`` with ``system_message`` attached, so
          checking afterwards cannot tell an authored ``raw_payload`` from a
          pre-formatted one and would reject a run that works.
        - The cache-hit path passes ``manifest.all_turns_source_loaded_payloads``.
          Conversations are never loaded on a HIT, so this is the only signal
          available; it is ``all`` rather than ``any``, but a mixed dataset
          cannot be populated with a system prompt in the first place because
          the miss path rejects it before ``mmap_cache.populate``.

        ``get_system_prompt()`` (--system-prompt / --system-prompt-file) is the
        only carrier checked because it is the only one that can coexist with
        authored payloads. The other source of ``conversation.system_message``,
        ``prefix_prompts.shared_system_length`` (--shared-system-prompt-length),
        is a ``SyntheticDataset``-only field: every loader that emits
        ``raw_payload`` is file-backed, and the CLI converter rejects the flag
        on file/public datasets (``_FILE_DATASET_INCOMPATIBLE_TRIGGERS``).
        """
        if self.run.cfg.get_system_prompt() is None or not has_raw_payload:
            return
        raise ValueError(
            "--system-prompt/--system-prompt-file is incompatible with a dataset "
            "whose turns carry their own raw_payload (raw_payload, inputs_json, "
            "and mooncake_trace in payload mode). Those payloads are sent to the "
            "server byte-for-byte, bypassing the payload formatting that puts the "
            "system message on the wire, so the prompt would be silently dropped. "
            "Either author the system message directly into the trace payloads, or "
            "use a dataset type that produces structured turns (e.g. single_turn / "
            "multi_turn / dag_jsonl)."
        )

    def _validate_loaded_fixed_schedule_timing(
        self,
        conversations: Sequence[Conversation | ConversationMetadata],
    ) -> None:
        """Reject untimed turns on root conversations under fixed-schedule phases.

        Complements config-time ``TimingResolver._validate_fixed_schedule_timing``
        (which only probes the first record): once all conversations are loaded or
        restored from cache, this validates every non-virtual turn of every root
        conversation so untimed later turns cannot fall through to immediate
        dispatch.
        """
        if not any(p.type == PhaseType.FIXED_SCHEDULE for p in self.run.cfg.phases):
            return

        for conv in conversations:
            validate_fixed_schedule_conversation_timing(conv)

    def _select_mmap_format(self, conversations: list[Conversation]) -> MemoryMapFormat:
        """Pick the dataset mmap format and refuse PAYLOAD_BYTES for body-mutators.

        This is the earliest authoritative point in the loader where the run's
        ``MemoryMapFormat`` is finalized. PAYLOAD_BYTES is the mmap fast path:
        workers stream pre-encoded bytes verbatim and skip the per-credit
        dispatch. Loaders that natively populate ``Turn.raw_payload``
        (raw_payload / inputs_json / mooncake_trace with a payload field) would
        otherwise silently bypass cache-bust marker injection. Refuse here with
        a clear, actionable error rather than at worker runtime.

        PAYLOAD_BYTES requires every turn across the dataset to carry
        ``raw_payload``. Mixes *across* conversations fall back to CONVERSATION
        (``_generate_input_payloads`` already enforces all-or-none *within* a
        conversation). A single conversation with mixed turns is rejected here
        for an early, actionable error.
        """
        for conv in conversations:
            raw_flags = [turn.raw_payload is not None for turn in conv.turns]
            if any(raw_flags) and not all(raw_flags):
                raw_indexes = [i for i, r in enumerate(raw_flags) if r]
                missing_indexes = [i for i, r in enumerate(raw_flags) if not r]
                raise ValueError(
                    f"conversation '{conv.session_id}' has mixed raw_payload "
                    f"state: turns {raw_indexes} have raw_payload, turns "
                    f"{missing_indexes} do not; raw_payload must be all-or-none "
                    f"per conversation"
                )

        has_any_raw = any(
            turn.raw_payload is not None
            for conv in conversations
            for turn in conv.turns
        )
        all_have_raw = has_any_raw and all(
            turn.raw_payload is not None
            for conv in conversations
            for turn in conv.turns
        )
        if not all_have_raw:
            # None have raw_payload, or some conversations do and others don't:
            # CONVERSATION can serialize both shapes. PAYLOAD_BYTES cannot.
            return MemoryMapFormat.CONVERSATION

        feature = self._body_mutating_feature()
        if feature is not None:
            raise ValueError(
                f"{feature} must mutate request bodies and is incompatible with the "
                "verbatim PAYLOAD_BYTES mmap fast path. Choose a headers-based "
                "routing mode / disable cache-bust, or use a dataset type that "
                "produces structured turns (e.g. single_turn / multi_turn / dag_jsonl)."
            )
        return MemoryMapFormat.PAYLOAD_BYTES

    def _run_mmap_paths(self) -> tuple[Path, Path]:
        """Return the (data, index) paths the backing store writes to.

        Mirrors MemoryMapDatasetBackingStore's path scheme: the run mmap dir is
        ``{MMAP_BASE_PATH or tmp}/aiperf_mmap_{benchmark_id}/`` with
        ``dataset.dat`` / ``index.dat`` (uncompressed) and ``.dat.zst`` for the
        compress_only (Kubernetes) variant.
        """
        base_path = Environment.DATASET.MMAP_BASE_PATH or Path(tempfile.gettempdir())
        mmap_dir = base_path / f"aiperf_mmap_{self.run.benchmark_id}"
        if self._compress_only:
            return mmap_dir / "dataset.dat.zst", mmap_dir / "index.dat.zst"
        return mmap_dir / "dataset.dat", mmap_dir / "index.dat"

    def _try_cache_lookup(self) -> mmap_cache.CacheHit | None:
        """Return a CacheHit when the run can reuse a cached mmap, else None.

        Sets ``self._cache_key_for_run`` when caching is applicable so the
        post-run populate writes under the same key.
        """
        if not mmap_cache.cache_enabled():
            return None
        try:
            key = mmap_cache.compute_cache_key_from_run(self.run)
        except Exception as e:
            self.warning(f"Skipping mmap cache: failed to compute key: {e!r}")
            return None
        if key is None:
            return None
        self._cache_key_for_run = key
        try:
            return mmap_cache.lookup(key, compressed=self._compress_only)
        except Exception as e:
            self.warning(f"Skipping mmap cache lookup: {e!r}")
            return None

    async def _configure_from_cache_hit(self, hit: mmap_cache.CacheHit) -> None:
        """Restore mmap files + metadata from a cache HIT, then init backing store.

        Restores ``dataset.dat`` / ``index.dat`` into the run's mmap dir so the
        rest of the pipeline (backing-store cleanup, worker mmap reads, k8s
        download) sees byte-identical files to a non-cached run. On a corrupt
        manifest, falls back to a MISS (``_cache_hit_used`` stays False).
        """
        self._reject_body_mutators_for_payload_bytes(hit.manifest.mmap_format)
        # Conversations are never loaded on a HIT, so the composition-path
        # guard in _configure_dataset never runs; re-check from the manifest
        # before adopting the cached bytes.
        self._reject_system_prompt_for_raw_payload(
            hit.manifest.all_turns_source_loaded_payloads
        )

        run_data_path, run_index_path = self._run_mmap_paths()
        await asyncio.to_thread(
            mmap_cache.restore_to_run_dir, hit, run_data_path, run_index_path
        )

        manifest = hit.manifest
        try:
            dataset_metadata = DatasetMetadata.model_validate_json(
                manifest.dataset_metadata_json
            )
        except Exception as e:
            self.warning(
                f"Cache HIT manifest dataset_metadata_json invalid; treating as MISS: {e!r}"
            )
            self._cache_hit_used = False
            with contextlib.suppress(OSError):
                run_data_path.unlink(missing_ok=True)
                run_index_path.unlink(missing_ok=True)
            # Drop the poisoned cache entry so post-run populate can heal it.
            # Without this, populate() sees an existing manifest and skips forever.
            if self._cache_key_for_run is not None:
                with contextlib.suppress(Exception):
                    mmap_cache.invalidate(self._cache_key_for_run)
            return

        try:
            self._validate_loaded_fixed_schedule_timing(dataset_metadata.conversations)
        except Exception:
            with contextlib.suppress(OSError):
                run_data_path.unlink(missing_ok=True)
                run_index_path.unlink(missing_ok=True)
            raise

        self.dataset_metadata = dataset_metadata

        self._default_context_mode = self.dataset_metadata.default_context_mode
        self._all_turns_source_loaded_payloads = (
            manifest.all_turns_source_loaded_payloads
        )

        BackingStoreClass = plugins.get_class(
            PluginType.DATASET_BACKING_STORE, DatasetBackingStoreType.MEMORY_MAP
        )
        self._backing_store = BackingStoreClass(
            benchmark_id=self.run.benchmark_id,
            compress_only=self._compress_only,
            format=MemoryMapFormat(manifest.mmap_format),
        )
        # On-disk files already exist; adopt them without running the writer.
        # The on-stop cleanup hook still unlinks the run mmap dir at shutdown.
        session_ids = [c.conversation_id for c in self.dataset_metadata.conversations]
        self._backing_store.adopt_existing_files(
            session_ids=session_ids,
            total_size_bytes=manifest.total_size_bytes,
            compressed_size_bytes=manifest.compressed_size_bytes,
        )

        client_metadata = self._backing_store.get_client_metadata()
        self._cache_hit_used = True

        self.info(
            f"sampling strategy: {self.dataset_metadata.sampling_strategy}, "
            f"unique conversations: {len(self.dataset_metadata.conversations)}, "
            f"unique turn count: {self.dataset_metadata.total_turn_count}"
        )
        notification = DatasetConfiguredNotification(
            service_id=self.service_id,
            metadata=self.dataset_metadata,
            client_metadata=client_metadata,
            benchmark_generation=self.run.benchmark_id,
            dataset_generation=_dataset_generation_of(client_metadata),
        )
        self._last_dataset_configured_notification = notification
        await self.publish(notification)

    def _populate_cache_after_run(self) -> None:
        """Write the just-finalized run's mmap files into the cache."""
        if self._cache_hit_used:
            return
        if self._cache_key_for_run is None or self._backing_store is None:
            return
        if self.dataset_metadata is None:
            return
        run_data_path, run_index_path = self._run_mmap_paths()
        if not run_data_path.exists() or not run_index_path.exists():
            return

        mmap_metadata = self._backing_store.get_client_metadata()
        manifest = mmap_cache.CacheManifest(
            cache_key=self._cache_key_for_run,
            created_at=time.time(),
            num_conversations=mmap_metadata.conversation_count,
            total_size_bytes=mmap_metadata.total_size_bytes,
            compressed=self._compress_only,
            compressed_size_bytes=mmap_metadata.compressed_size_bytes,
            mmap_format=str(mmap_metadata.format),
            default_context_mode=(
                str(self._default_context_mode)
                if self._default_context_mode is not None
                else None
            ),
            all_turns_source_loaded_payloads=self._all_turns_source_loaded_payloads,
            aiperf_version=mmap_cache.aiperf_cache_identity(),
            dataset_metadata_json=self.dataset_metadata.model_dump_json(),
        )
        try:
            mmap_cache.populate(
                cache_key=self._cache_key_for_run,
                run_data_path=run_data_path,
                run_index_path=run_index_path,
                manifest=manifest,
            )
        except Exception as e:
            self.warning(f"Failed to populate mmap cache: {e!r}")

    async def _prepare_conversation_payloads(
        self, conversations: list[Conversation]
    ) -> None:
        """Prepare unadopted payloads while preserving shutdown cancellation."""
        endpoint_meta: EndpointMetadata = plugins.get_endpoint_metadata(
            self.run.cfg.endpoint.type
        )
        if endpoint_meta.requires_inline_media:
            try:
                await self._convert_media_urls_to_inline(conversations)
            except Exception as error:
                if self.stop_requested:
                    raise asyncio.CancelledError from error
                raise

        if self.stop_requested:
            raise asyncio.CancelledError

        # Pre-format payloads after all mutations (media rewriting, etc.) are
        # complete. Safe only when every turn's payload is fully deterministic
        # at compose time: single-turn conversations, or multi-turn with
        # pre-canned assistant responses (WITH_RESPONSES context modes).
        # Keep these conversations local until the worker finishes: cancellation
        # must not leave it mutating a dataset already adopted by the service.
        try:
            await asyncio.to_thread(self._preformat_payloads, conversations)
        except Exception as error:
            if self.stop_requested:
                raise asyncio.CancelledError from error
            raise
        if self.stop_requested:
            raise asyncio.CancelledError

    async def _configure_dataset(self) -> None:
        self.dataset_configured.clear()
        context_mode = None
        detected_type = None

        accuracy_cfg = self.run.cfg.accuracy
        accuracy_enabled = accuracy_cfg.enabled if accuracy_cfg else False
        default_dataset = self.run.cfg.get_default_dataset()

        if accuracy_enabled:
            conversations = await self._load_accuracy_dataset()
        elif isinstance(default_dataset, PublicDataset):
            (
                conversations,
                context_mode,
                detected_type,
            ) = await self._load_public_dataset()
        elif isinstance(default_dataset, FileDataset) or (
            getattr(default_dataset, "path", None) is not None
        ):
            # Use CUSTOM composer if the dataset is file-backed (FileDataset
            # or any composed/file-source variant exposing a `path`). The
            # composer auto-infers the format.
            (
                conversations,
                context_mode,
                detected_type,
            ) = await self._load_composed_dataset(ComposerType.CUSTOM)
        else:
            (
                conversations,
                context_mode,
                detected_type,
            ) = await self._load_synthetic_dataset()

        # Capture pre-preformat raw_payload state. Once _preformat_payloads
        # runs, synthesized turns also gain raw_payload, which would falsely
        # trip the "payloads are pre-built" inputs.json skip in the caller.
        all_turns_source_loaded_payloads = bool(conversations) and all(
            turn.raw_payload is not None
            for conv in conversations
            for turn in conv.turns
        )

        # Same pre-preformat window as the capture above, for the same reason:
        # once _preformat_payloads runs, a synthesized raw_payload (which does
        # carry the system message) is indistinguishable from an authored one.
        self._reject_system_prompt_for_raw_payload(
            any(
                turn.raw_payload is not None
                for conv in conversations
                for turn in conv.turns
            )
        )

        self._validate_loaded_fixed_schedule_timing(conversations)

        await self._prepare_conversation_payloads(conversations)

        mmap_format = self._select_mmap_format(conversations)

        # Initialize backing store and stream conversations to mmap files.
        # Created here (not in __init__) so the resolved mmap format is applied.
        BackingStoreClass = plugins.get_class(
            PluginType.DATASET_BACKING_STORE, DatasetBackingStoreType.MEMORY_MAP
        )
        backing_store = BackingStoreClass(
            benchmark_id=self.run.benchmark_id,
            compress_only=self._compress_only,
            format=mmap_format,
        )
        try:
            await backing_store.initialize()
            conversations_dict = {conv.session_id: conv for conv in conversations}
            await backing_store.add_conversations(conversations_dict)
            await backing_store.finalize()
            # In Kubernetes mode (compress_only=True), files are already compressed
            # during finalize(). In local mode, uncompressed files are used directly.

            mmap_metadata = backing_store.get_client_metadata()
            self.info(f"Backing store finalized: {mmap_metadata}")

            # In Kubernetes mode, workers wait for DatasetDownloadedNotification from
            # WorkerPodManager which provides local file paths. We still send mmap_metadata
            # which has the control plane paths (ignored by workers in Kubernetes mode).
            client_metadata: DatasetClientMetadata = mmap_metadata
            if self._is_kubernetes_run():
                self.info(
                    "Kubernetes mode: workers will wait for DatasetDownloadedNotification "
                    "from WorkerPodManager before accessing dataset"
                )

            sampling_strategy = getattr(default_dataset, "sampling", None)
            dataset_metadata = DatasetMetadata(
                conversations=[
                    conversation.metadata() for conversation in conversations
                ],
                sampling_strategy=sampling_strategy,
                default_context_mode=context_mode,
            )
            self.info(
                f"sampling strategy: {dataset_metadata.sampling_strategy}, "
                f"unique conversations: {len(dataset_metadata.conversations)}, "
                f"unique turn count: {dataset_metadata.total_turn_count}"
            )
            # Note: dataset_configured event is set in _configure_dataset_client_and_free_memory()
            # after the dataset client is initialized, to avoid a race condition where fallback
            # requests arrive before the client is ready.
            notification = DatasetConfiguredNotification(
                service_id=self.service_id,
                metadata=dataset_metadata,
                client_metadata=client_metadata,
                benchmark_generation=self.run.benchmark_id,
                dataset_generation=_dataset_generation_of(client_metadata),
            )
            if self.stop_requested:
                raise asyncio.CancelledError
        except (Exception, asyncio.CancelledError) as error:
            try:
                await backing_store.stop()
            except Exception as cleanup_error:
                self.exception(
                    f"Backing store cleanup failed after configuration error: {cleanup_error!r}"
                )
            if self.stop_requested and not isinstance(error, asyncio.CancelledError):
                raise asyncio.CancelledError from error
            raise

        self._backing_store = backing_store
        self.dataset = conversations_dict
        self._conversation_ids_cache = [
            conversation.session_id for conversation in conversations
        ]
        self._all_turns_source_loaded_payloads = all_turns_source_loaded_payloads
        self._default_context_mode = context_mode
        self._detected_dataset_type = detected_type
        self.dataset_metadata = dataset_metadata
        self._last_dataset_configured_notification = notification
        await self.publish(notification)
        self._start_dataset_rebroadcast(notification)

    @on_request(MessageType.DATASET_CONFIG_STATUS_REQUEST)
    async def _handle_dataset_config_status_request(
        self, message: DatasetConfigStatusRequest
    ) -> DatasetConfigStatusResponse:
        """Return the published configuration to a late subscriber."""
        self.debug(
            lambda: f"Handling dataset config status request from {message.service_id}"
        )
        return DatasetConfigStatusResponse(
            service_id=self.service_id,
            request_id=message.request_id,
            notification=self._last_dataset_configured_notification,
        )

    def _start_dataset_rebroadcast(
        self, notification: DatasetConfiguredNotification
    ) -> None:
        """Re-announce the dataset for a bounded window so late pods catch up.

        Kubernetes only. This notification is the sole way a WorkerGroupManager
        learns a dataset exists, and it is a plain pub/sub broadcast: a worker
        pod whose containers subscribe after it fires receives nothing, never
        downloads, and its workers can never become dispatchable. Sibling pods
        in a JobSet routinely start seconds apart, so that window is real.

        Re-announcing is safe because every consumer is idempotent on the
        repeat: the WorkerGroupManager short-circuits once the dataset is
        downloaded, and a Kubernetes Worker defers to the pod-local download.
        """
        if not self._is_kubernetes_run():
            return
        self._dataset_rebroadcast_task = self.execute_async(
            self._rebroadcast_dataset_configured(notification)
        )

    async def _rebroadcast_dataset_configured(
        self, notification: DatasetConfiguredNotification
    ) -> None:
        """Re-publish the dataset notification on an interval, then stop."""
        interval = Environment.DATASET.REBROADCAST_INTERVAL
        deadline = time.perf_counter() + Environment.DATASET.REBROADCAST_WINDOW
        while time.perf_counter() < deadline:
            await asyncio.sleep(interval)
            if self.stop_requested:
                return
            await self.publish(notification)

    @on_request(MessageType.CONVERSATION_REQUEST)
    async def _handle_conversation_request(
        self, message: ConversationRequestMessage
    ) -> ConversationResponseMessage:
        """Handle a conversation request using the dataset client."""
        self.debug(lambda: f"Handling conversation request: {message}")

        await self._wait_for_dataset_configuration()

        if self._dataset_client is None:
            if self._compress_only:
                raise self._service_error(
                    "DatasetManager cannot serve requests in Kubernetes mode. "
                    "Workers should handle all conversation requests.",
                )
            raise self._service_error(
                "Dataset client is not initialized. Dataset must be configured before handling requests.",
            )

        conversation = await self._get_conversation_for_serving(message.conversation_id)

        self.trace_or_debug(
            lambda: f"Sending conversation response: {conversation}",
            lambda: f"Sending conversation response with id: {conversation.session_id}",
        )
        return ConversationResponseMessage(
            service_id=self.service_id,
            request_id=message.request_id,
            conversation=conversation,
        )

    async def _get_conversation_for_serving(self, conversation_id: str) -> Conversation:
        """Fetch a Conversation for the fallback request path.

        PAYLOAD_BYTES stores persist only pre-encoded wire bytes, so their
        ``get_conversation`` raises MemoryMapSerializationError; reconstruct a
        minimal Conversation from the per-turn payload bytes instead. This
        keeps the fallback server usable for workers whose local mmap client
        is not ready yet (e.g. a worker that subscribed after the cache-HIT
        configure broadcast) -- the reconstructed turns carry the verbatim
        ``raw_payload``, so the session path still replays the authored bytes.
        """
        assert self._dataset_client is not None
        try:
            return await self._dataset_client.get_conversation(conversation_id)
        except KeyError:
            raise self._service_error(
                f"Conversation {conversation_id} not found in dataset.",
            ) from None
        except MemoryMapSerializationError:
            conversation = await self._conversation_from_payload_bytes(conversation_id)
            if conversation is None:
                raise self._service_error(
                    f"Conversation {conversation_id} not found in dataset.",
                ) from None
            return conversation

    async def _conversation_from_payload_bytes(
        self, conversation_id: str
    ) -> Conversation | None:
        """Rebuild a minimal Conversation from per-turn payload bytes.

        Restores ``max_tokens`` / ``timestamp`` from index metadata (or wire
        JSON for legacy indexes) so metric enrichment stays live on the
        PAYLOAD_BYTES fallback path.

        Returns None when the client store has no payload-bytes API or the
        conversation has no payload turns (caller reports not-found).
        """
        get_payload_turn = getattr(self._dataset_client, "get_payload_turn", None)
        if get_payload_turn is not None:
            turns: list[Turn] = []
            turn_index = 0
            while (
                payload_turn := await get_payload_turn(conversation_id, turn_index)
            ) is not None:
                turns.append(turn_from_payload_turn(payload_turn))
                turn_index += 1
            if not turns:
                return None
            return Conversation(
                session_id=conversation_id,
                turns=turns,
                context_mode=self._default_context_mode,
            )

        # Legacy clients only expose get_payload_bytes.
        get_payload_bytes = getattr(self._dataset_client, "get_payload_bytes", None)
        if get_payload_bytes is None:
            return None
        turns = []
        turn_index = 0
        while (
            payload_bytes := await get_payload_bytes(conversation_id, turn_index)
        ) is not None:
            turns.append(Turn(role="user", raw_payload=orjson.loads(payload_bytes)))
            turn_index += 1
        if not turns:
            return None
        return Conversation(
            session_id=conversation_id,
            turns=turns,
            context_mode=self._default_context_mode,
        )

    @on_request(MessageType.CONVERSATION_TURN_REQUEST)
    async def _handle_conversation_turn_request(
        self, message: ConversationTurnRequestMessage
    ) -> ConversationTurnResponseMessage:
        """Handle a turn request using the dataset client."""
        self.debug(lambda: f"Handling turn request: {message}")

        await self._wait_for_dataset_configuration()

        if self._dataset_client is None:
            if self._compress_only:
                raise self._service_error(
                    "DatasetManager cannot serve requests in Kubernetes mode. "
                    "Workers should handle all conversation requests.",
                )
            raise self._service_error(
                "Dataset client is not initialized. Dataset must be configured before handling requests.",
            )

        conversation = await self._get_conversation_for_serving(message.conversation_id)

        if message.turn_index >= len(conversation.turns):
            raise self._service_error(
                f"Turn index {message.turn_index} is out of range for conversation {message.conversation_id}.",
            )

        turn = conversation.turns[message.turn_index]

        self.trace_or_debug(
            lambda: f"Sending turn response: {turn}",
            "Sending turn response",
        )
        return ConversationTurnResponseMessage(
            service_id=self.service_id,
            request_id=message.request_id,
            turn=turn,
        )

    async def _wait_for_dataset_configuration(self) -> None:
        """Wait for the dataset to be configured if it is not already."""
        if not self.dataset_configured.is_set():
            self.debug(
                "Dataset not configured. Waiting for dataset to be configured..."
            )
            await asyncio.wait_for(
                self.dataset_configured.wait(),
                timeout=Environment.DATASET.CONFIGURATION_TIMEOUT,
            )

    @on_stop
    async def _cleanup(self) -> None:
        """Clean up the backing store, dataset client, and associated mmap files."""
        if self._dataset_client is not None:
            await self._dataset_client.stop()
            self.debug("Dataset client cleanup complete")
        if self._backing_store is not None:
            await self._backing_store.stop()
            self.debug("Backing store cleanup complete")


def main() -> None:
    """Main entry point for the dataset manager."""

    from aiperf.common.bootstrap import bootstrap_and_run_service
    from aiperf.plugin.enums import ServiceType

    bootstrap_and_run_service(ServiceType.DATASET_MANAGER)


if __name__ == "__main__":
    main()
