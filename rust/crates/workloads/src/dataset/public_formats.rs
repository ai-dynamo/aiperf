// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public/Hugging Face, ShareGPT, and accuracy dataset formats.
//!
//! Remote Hugging Face rows use the documented Dataset Viewer `/rows` API in
//! pages of at most 100. Revision-pinned sources resolve the Hub revision to an
//! immutable commit and decode the repository's Parquet/JSON/JSONL/CSV
//! artifacts directly.

/// Package handle applying this crate's public/benchmark dataset-format bundle.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinPublicDatasetFormats;

/// Private marker selecting this bundle's dataset-format registrations.
struct BuiltinPublicDatasetFormatsMarker;

/// The bundle selector a built-in public dataset-format declaration names.
pub(crate) fn builtin_public_dataset_formats_bundle_type_id() -> std::any::TypeId {
    std::any::TypeId::of::<BuiltinPublicDatasetFormatsMarker>()
}

impl BuiltinPublicDatasetFormats {
    /// Apply this bundle's dataset-format registrations to `registry`.
    pub fn apply(
        registry: &mut crate::dataset::loaders::LoaderRegistry,
    ) -> crate::dataset::Result<()> {
        crate::dataset::loaders::apply_dataset_format_bundle::<BuiltinPublicDatasetFormatsMarker>(
            registry,
        )
    }
}

/// Link anchor for this crate's dataset-format registrations.
///
/// A crate that composes the dataset-format registry calls this so the linker
/// keeps this crate, and with it every format it registers, in the binary.
#[inline(never)]
pub fn link() {
    std::hint::black_box(BuiltinPublicDatasetFormats);
}

pub mod accuracy;
mod benchmarks;
mod h_cua_perf;
mod huggingface;
mod mooncake_hf;
mod sharegpt;
mod speed_bench;
mod support;

#[cfg(test)]
mod production_path_tests;
#[cfg(test)]
mod test_hf_conversation_oracle_goldens;
#[cfg(test)]
mod test_support;

#[cfg(test)]
mod local_parquet_declarations {
    use crate::dataset::loader::DatasetLoader;

    use crate::dataset::public_formats::accuracy::AccuracyDatasetLoader;
    use crate::dataset::public_formats::benchmarks::{
        MmvuDatasetLoader, MtBenchDatasetLoader, SpecBenchDatasetLoader, SpeedBenchDatasetLoader,
    };
    use crate::dataset::public_formats::huggingface::{
        HfAutoDatasetLoader, HfConversationDatasetLoader, HfInstructionDatasetLoader,
    };
    use crate::dataset::public_formats::sharegpt::ShareGptDatasetLoader;

    /// Every format that loads through `load_public_rows` reads a local Parquet
    /// file, because `jsonl_or_json_rows` has an explicit Parquet branch. Each
    /// must therefore declare it: `reads_parquet` defaults to false, and the
    /// local-Parquet gate refuses a `.parquet` path for a format that does not
    /// declare it, even though the oracle runs that input.
    ///
    /// `reads_parquet_directories` stays false — the shared reader takes one
    /// file, not a shard directory.
    #[test]
    fn public_dataset_loaders_declare_local_parquet() {
        let loaders: [(&str, &dyn DatasetLoader); 9] = [
            ("accuracy", &AccuracyDatasetLoader),
            ("mmvu", &MmvuDatasetLoader),
            ("mt_bench", &MtBenchDatasetLoader),
            ("spec_bench", &SpecBenchDatasetLoader),
            ("speed_bench", &SpeedBenchDatasetLoader::PUBLIC),
            ("hf", &HfAutoDatasetLoader::default()),
            ("hf_conversation", &HfConversationDatasetLoader),
            ("hf_instruction_response", &HfInstructionDatasetLoader),
            ("sharegpt", &ShareGptDatasetLoader),
        ];
        for (name, loader) in loaders {
            assert_eq!(loader.name(), name);
            assert!(
                loader.reads_parquet(),
                "{name} loads through load_public_rows, which reads local Parquet"
            );
            assert!(
                !loader.reads_parquet_directories(),
                "{name} takes one file, not a shard directory"
            );
        }
    }
}
