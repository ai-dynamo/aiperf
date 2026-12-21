// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hash-derived random-number substrate for AIPerf.
//!
//! Streams are derived from the run root seed and component identifier alone,
//! never from creation or draw order. The native backend
//! ([`RustRandomGenerator`]) derives with BLAKE3 and draws from `rand_pcg`'s
//! `Pcg64`; the Python-parity backend ([`PythonRandomGenerator`]) derives with
//! SHA-256 and draws from a CPython Mersenne Twister plus a numpy-compatible
//! PCG64, preserving Python AIPerf's behavior byte-for-byte.
//!
//! [`agent_loadgen_v1`] is a second external-compatibility derivation, for the
//! `agent-loadgen` oracle's generated agent workloads. It is not an
//! [`RngRoot`] derivation: its root is the profile seed, and it returns
//! `rand::rngs::StdRng`.
//!
//! [`os_entropy`] reads the OS CSPRNG directly, with no seed: bytes for fresh
//! incarnations, secrets, capabilities and ownership labels. Reproducible
//! emitted identities stay derived.

pub mod agent_loadgen;
pub mod compat;
pub mod configured;
pub mod derive;
pub mod dist;
pub mod error;
pub mod generator;
pub mod hash_id;
pub mod namespace;
pub mod os_entropy;
pub mod random_generator;

pub use agent_loadgen::agent_loadgen_v1;
pub use compat::python_mt::PythonMt19937;
pub use compat::python_random::PythonRandomGenerator;
pub use configured::{
    ConfiguredRandomGenerator, RuntimeRngBackend, configured_runtime_rng_backend,
    with_runtime_rng_backend,
};
pub use derive::{DerivedRandomGenerator, RngRoot, derive_seed_parts, derive_seed_u64};
pub use dist::{
    DistributionSampler, EmpiricalDistribution, EmpiricalPoint, FixedDistribution,
    LogNormalDistribution, MultimodalDistribution, NormalDistribution, PeakEntry,
    SamplingDistribution, SamplingRng, SequenceLengthDistribution, SequenceLengthPair,
    SequenceSampler,
};
pub use error::{Result, RngError};
pub use generator::RustRandomGenerator;
pub use hash_id::{
    HashIdRandomGenerator, HashIdSeedPlan, HashIdSource, PythonHashIdRandomGenerator,
};
pub use random_generator::{RandomGenerator, RuntimeRandomGenerator};
