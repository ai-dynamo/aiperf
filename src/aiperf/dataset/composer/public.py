# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from aiperf.common.models import Conversation
from aiperf.common.tokenizer import Tokenizer
from aiperf.config.dataset import PublicDataset
from aiperf.dataset.composer.base import BaseDatasetComposer
from aiperf.plugin import plugins
from aiperf.plugin.enums import PluginType, PublicDatasetType

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun


class PublicDatasetComposer(BaseDatasetComposer):
    """Composer for public benchmark datasets loaded from remote sources.

    Instantiates the appropriate public dataset loader using plugin metadata,
    loads the dataset, and finalizes all turns with model name and max_tokens.
    """

    def __init__(self, *, run: BenchmarkRun, tokenizer: Tokenizer | None, **kwargs):
        super().__init__(run=run, tokenizer=tokenizer, **kwargs)

        dataset = run.cfg.get_default_dataset()
        if not isinstance(dataset, PublicDataset):
            raise ValueError("PublicDatasetComposer requires a public dataset.")
        self._public_dataset = dataset
        self.source_sha256: str | None = None
        self.source_hf_commit: str | None = None

    def create_dataset(self) -> list[Conversation]:
        raise NotImplementedError("Use create_dataset_async() for public datasets")

    async def create_dataset_async(self) -> list[Conversation]:
        """Load and finalize a public benchmark dataset.

        Returns:
            list[Conversation]: Finalized conversations ready for benchmarking.
        """
        dataset_type: PublicDatasetType = self._public_dataset.dataset

        LoaderClass = plugins.get_class(PluginType.PUBLIC_DATASET_LOADER, dataset_type)

        loader_kwargs = await asyncio.to_thread(
            self._build_loader_kwargs, dataset_type, LoaderClass
        )
        loader = LoaderClass(
            run=self.run,
            tokenizer=self.tokenizer,
            **loader_kwargs,
        )

        data = await loader.load_dataset()
        self.source_sha256 = getattr(loader, "source_sha256", None)
        self.source_hf_commit = getattr(loader, "source_hf_commit", None)
        conversations = await loader.convert_to_conversations(data)

        await asyncio.to_thread(self._finalize_dataset, conversations)
        return conversations

    def _finalize_dataset(self, conversations: list[Conversation]) -> None:
        for conversation in conversations:
            for turn in conversation.turns:
                self._finalize_turn(turn)
        self._finalize_conversations(conversations)

    def _build_loader_kwargs(
        self, dataset_type: PublicDatasetType, loader_class: type
    ) -> dict[str, Any]:
        """Build loader constructor kwargs from plugin metadata.

        Reads HF-specific fields from the plugin metadata and returns only the
        non-None values so that non-HF loaders (e.g. ShareGPT) receive no
        unexpected kwargs.

        Args:
            dataset_type: The public dataset plugin name.
            loader_class: The loader class about to be instantiated. Used to
                validate that opt-in metadata fields (e.g. ``multi_turn``) are
                actually declared on the constructor before forwarding them,
                so users learn about misconfigurations instead of silently
                getting the default behavior.

        Returns:
            dict of kwargs to pass to the loader constructor.
        """
        loader_metadata = plugins.get_public_dataset_loader_metadata(dataset_type)
        kwargs: dict[str, Any] = {}

        # ``--hf-weka-dataset`` names the HF repo for the generic weka_hf loader
        # at runtime; it overrides the (None) registered ``hf_dataset_name``. The
        # CLI converter already auto-selects weka_hf and rejects pairing it with
        # any other dataset, so only the repo lookup is needed here.
        hf_weka_dataset = getattr(self._public_dataset, "hf_weka_dataset", None)
        hf_mooncake_dataset = getattr(self._public_dataset, "hf_mooncake_dataset", None)
        mooncake_trace_to_hf_mapping = getattr(
            self._public_dataset, "mooncake_trace_to_hf_mapping", None
        )
        hf_mooncake_split = getattr(self._public_dataset, "hf_mooncake_split", None)
        hf_dataset_name = (
            hf_mooncake_dataset or hf_weka_dataset or loader_metadata.hf_dataset_name
        )
        if hf_dataset_name is not None:
            kwargs["hf_dataset_name"] = hf_dataset_name
            kwargs["hf_split"] = hf_mooncake_split or loader_metadata.hf_split
            cli_subset = self._public_dataset.hf_subset
            subset = cli_subset if cli_subset is not None else loader_metadata.hf_subset
            if subset is not None:
                kwargs["hf_subset"] = subset

        optional_fields = {
            "prompt_column": loader_metadata.prompt_column,
            "image_column": loader_metadata.image_column,
            "video_column": loader_metadata.video_column,
            "audio_column": loader_metadata.audio_column,
            "prompt_template": loader_metadata.prompt_template,
            "field_mapping": mooncake_trace_to_hf_mapping or None,
        }
        kwargs.update({k: v for k, v in optional_fields.items() if v is not None})

        if loader_metadata.conversation_column is not None:
            kwargs["conversation_column"] = loader_metadata.conversation_column
            kwargs["message_content_key"] = loader_metadata.message_content_key

        if loader_metadata.multi_turn:
            self._set_opt_in_kwarg(
                kwargs,
                loader_class,
                dataset_type,
                name="multi_turn",
                value=True,
                supporting_loaders=(
                    "HFConversationDatasetLoader, SpeedBenchPublicLoader, "
                    "SpecBenchLoader"
                ),
            )

        if loader_metadata.category is not None:
            self._set_opt_in_kwarg(
                kwargs,
                loader_class,
                dataset_type,
                name="category",
                value=loader_metadata.category,
                supporting_loaders="SpeedBenchPublicLoader",
            )

        if loader_metadata.streaming:
            kwargs["streaming"] = loader_metadata.streaming

        if loader_metadata.is_trace:
            self._inject_trace_kwargs(loader_metadata, kwargs)

        if self._public_dataset.filters:
            if not self._loader_accepts_kwarg(loader_class, "filters"):
                raise ValueError(
                    f"Public dataset {dataset_type!r} does not support --dataset-filter"
                )
            kwargs["filters"] = self._public_dataset.filters

        return kwargs

    def _set_opt_in_kwarg(
        self,
        kwargs: dict[str, Any],
        loader_class: type,
        dataset_type: str,
        *,
        name: str,
        value: Any,
        supporting_loaders: str,
    ) -> None:
        """Forward an opt-in metadata field, rejecting loaders that can't take it.

        These fields are declared per-entry in plugins.yaml but only a handful of
        loaders accept them, so a typo would otherwise surface as a TypeError
        from the loader constructor rather than a message naming the entry.

        Raises:
            ValueError: If ``loader_class.__init__`` does not declare ``name``.
        """
        if not self._loader_accepts_kwarg(loader_class, name):
            raise ValueError(
                f"Loader {loader_class.__name__} for dataset {dataset_type!r} does "
                f"not support the {name!r} metadata field. Remove {name!r} from "
                f"this loader's plugin metadata, or use a loader that declares "
                f"{name!r} on its constructor (e.g. {supporting_loaders})."
            )
        kwargs[name] = value

    def _inject_trace_kwargs(
        self, loader_metadata: Any, kwargs: dict[str, Any]
    ) -> None:
        """Mirror CustomDatasetComposer's trace-loader plumbing.

        Trace public datasets (e.g. weka_hf) decode ``hash_ids`` into prompt
        text from a tokenizer-backed prompt generator's ``_tokenized_corpus``,
        the same way custom trace loaders do. Coding-agent traces register
        ``default_prompt_corpus: coding`` so the reconstructed prompts resemble
        real tool-use content; using the wrong corpus produces different request
        bytes / ISL token counts. ``--prompt-corpus`` overrides the default.
        """
        from aiperf.dataset.generator.corpus import resolve_prompt_generator

        if self.prompt_generator is None:
            raise ValueError(
                "Trace public datasets require a tokenizer for prompt synthesis. "
                "Ensure the endpoint supports tokenization or provide a --tokenizer."
            )

        kwargs["prompt_generator"] = resolve_prompt_generator(
            corpus=self.run.cfg.get_prompt_corpus(),
            default_corpus=loader_metadata.default_prompt_corpus,
            tokenizer=self.prompt_generator.tokenizer,
            prompts=self._synthetic_prompts,
            prefix_prompts=None,
        )

        if loader_metadata.default_block_size is not None:
            kwargs["default_block_size"] = loader_metadata.default_block_size
