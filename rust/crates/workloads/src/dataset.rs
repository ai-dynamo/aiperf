// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified dataset substrate for every AIPerf execution mode.
//!
//! This module owns the dataset model, loader contracts, resident runtime
//! dataset, request materialization, snapshots, and sampling. Synthetic content
//! generation lives in `crate::dataset::synthesis`; the format loaders,
//! composers, and the loader registry live in `crate::dataset::loaders`.
//!
//! Text, preformatted messages, raw request bodies, tools, headers, and
//! multimodal content are interned once in parentless packed storage. Programs
//! retain prompt and transcript ordering under the same shared dataset owner.

mod declaration;
#[cfg(test)]
use aiperf_test_support::env_guard;

pub mod dataset_timing;
pub mod error;
pub mod fetch;
pub mod graph_input_config;
mod memory;
pub mod model;
pub(crate) mod netrc;
pub mod program_bindings;
pub mod program_lowering;
pub mod pydantic_lax;
pub mod rayon_width;
pub mod remote;
pub mod remote_ref;
pub mod request;
pub mod runtime_dataset;
pub mod sampler;
pub mod snapshot;

/// Package handle applying every sampler declared in this crate.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinSamplers;

/// Private marker selecting this crate's sampler registrations.
struct BuiltinSamplersMarker;

impl BuiltinSamplers {
    /// Apply this crate's sampler registrations to `registry`.
    pub fn apply(registry: &mut SamplerRegistry) -> Result<()> {
        apply_sampler_bundle::<BuiltinSamplersMarker>(registry)
    }
}

pub use declaration::{
    DeclarationOrigin, SAMPLER_REGISTRATIONS, SamplerRegistration, apply_sampler_bundle,
};
pub use error::{DatasetError, Result};
pub use fetch::{DatasetFetcher, HttpDatasetFetcher};
pub use loader::{
    DatasetLoader, DatasetProbe, DatasetSource, LoadConfig, RawRow, RowOrigin, TraceWindow,
};
pub use media::{InlineMediaResolver, MediaResolver, PrefetchMediaResolver};
pub use request::{
    BuiltinEndpointResolver, ConversationSession, EndpointRequestMaterializer, EndpointResolver,
    MaterializedRequest, RequestMaterializer, TraceHashAwareRequestMaterializer,
    WsRequestMaterializer,
};
pub use runtime_dataset as dataset;
pub use runtime_dataset::{Dataset, DatasetMetadata, ResidentDatasetView, TurnEndpointLookup};
pub use sampler::ResidentPosition;
pub use sampler::{
    RandomSampler, RandomSamplerFactory, Sampler, SamplerFactory, SamplerRegistry,
    SequentialSampler, SequentialSamplerFactory, SharedSampler, ShuffleSampler,
    ShuffleSamplerFactory,
};
pub use snapshot::{PreparedDatasetSnapshot, PreparedDatasetSnapshotLimits};
pub mod huggingface;
pub mod loader;
pub mod media;
pub mod synthesis;

/// Declare every stock dataset-format bundle module and reference its anchor.
///
/// One catalog entry emits the module declaration and calls that module's
/// `link()` anchor, so a bundle cannot be declared without being anchored and
/// one list feeds both. The entry spells `pub mod <module>;` so the module
/// declarations stay visible to source tools that resolve module paths, and the
/// catalog publishes the same list as `DATASET_FORMAT_BUNDLE_MODULES`.
///
/// The anchors are the retention references this crate makes explicit. Whether a
/// particular registration needs its module's anchor is a linker property, not a
/// claim this catalog makes: the production listing is the executable check that
/// the stock inventory survives, and exact per-registration census coverage is
/// a separate gate.
///
/// Composition roots call the generated `link()` instead of repeating a
/// per-bundle anchor list. The engine census guard compares the bundle modules
/// discovered in the workspace against the module list this catalog publishes,
/// and fails when one is missing or when the production composition root does
/// not call `link()`.
macro_rules! dataset_format_bundles {
    ($(pub mod $module:ident;)+) => {
        $(pub mod $module;)+

        /// The stock bundle modules this catalog declares, in declaration order.
        ///
        /// The engine census guard compares the bundle modules discovered in the
        /// workspace against this list, so a bundle module that exists but is not
        /// declared here fails the guard instead of losing its formats silently.
        pub const DATASET_FORMAT_BUNDLE_MODULES: &[&str] = &[$(stringify!($module)),+];

        /// Reference every stock bundle's `link()` anchor from one place.
        ///
        /// The anchors are the retention references for the modules this catalog
        /// declares; a module the catalog omits can lose its formats.
        #[inline(never)]
        pub fn link() {
            $( $module::link(); )+
        }
    };
}

dataset_format_bundles!(
    pub mod asr;
    pub mod baseten;
    pub mod exgentic;
    pub mod loaders;
    pub mod public_formats;
);
