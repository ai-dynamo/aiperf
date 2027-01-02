// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Feature-closure fixture for the provider dialect DTOs the sink tests decode.
//!
//! `cargo test -p aiperf-engine --all-features` enables every feature of
//! *this* package only; `aiperf-core`'s `grpc-kserve`, `grpc-sglang` and
//! `grpc-vllm` features reach the test build solely through the
//! `[dev-dependencies]` entry. The sink's product code stays transport-neutral
//! and uses only the always-on `grpc_protocols` contracts, so the forwards must
//! never move into the `grpc` feature. This focused test names the three paths
//! so a dropped forward fails as a feature-closure regression.

#[test]
fn kserve_sglang_and_vllm_provider_messages_are_in_the_test_feature_closure() {
    // Resolves only under `grpc-kserve`.
    let kserve = std::any::type_name::<aiperf_core::grpc_protocols::kserve::ModelInferRequest>();
    // Resolves only under `grpc-sglang`.
    let sglang = std::any::type_name::<aiperf_core::grpc_protocols::sglang::GenerateRequest>();
    // Resolves only under `grpc-vllm`.
    let vllm = std::any::type_name::<aiperf_core::grpc_protocols::vllm::GenerateRequest>();
    assert!(kserve.ends_with("ModelInferRequest"), "{kserve}");
    assert!(sglang.ends_with("GenerateRequest"), "{sglang}");
    assert!(vllm.ends_with("GenerateRequest"), "{vllm}");
}
