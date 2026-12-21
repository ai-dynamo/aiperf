// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Feature-closure fixture for the provider dialect DTOs this suite decodes.
//!
//! `cargo test -p aiperf-engine --all-features` enables every feature of
//! *this* package only; `aiperf-core`'s `grpc-riva` and `grpc-sglang`
//! features reach the test build solely through the `[dev-dependencies]` entry.
//! Dropping either forward breaks compilation of the real Riva/SGLang
//! integration fixtures; this focused test names the two paths so the failure
//! reads as a feature-closure regression instead of an unrelated import error.

#[test]
fn riva_and_sglang_provider_messages_are_in_the_test_feature_closure() {
    // Resolves only under `grpc-riva`.
    let riva = std::any::type_name::<aiperf_core::grpc_protocols::riva::riva_proto::RequestId>();
    // Resolves only under `grpc-sglang`.
    let sglang = std::any::type_name::<aiperf_core::grpc_protocols::sglang::GenerateRequest>();
    assert!(riva.ends_with("RequestId"), "{riva}");
    assert!(sglang.ends_with("GenerateRequest"), "{sglang}");
}
