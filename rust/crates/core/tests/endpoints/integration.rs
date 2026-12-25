// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/audio_transcription_contract.rs"]
mod audio_transcription_contract;
#[path = "integration/grpc_operation.rs"]
mod grpc_operation;
#[cfg(feature = "grpc-sglang")]
#[path = "integration/grpc_request_wire.rs"]
mod grpc_request_wire;
#[cfg(feature = "grpc-kserve")]
#[path = "integration/kserve_grpc.rs"]
mod kserve_grpc;
#[path = "integration/nim_image_retrieval.rs"]
mod nim_image_retrieval;
#[path = "integration/openai_text_contract.rs"]
mod openai_text_contract;
#[path = "integration/prepared_program_policy.rs"]
mod prepared_program_policy;
#[path = "integration/program_envelopes.rs"]
mod program_envelopes;
#[path = "integration/raw_template_response_contract.rs"]
mod raw_template_response_contract;
#[path = "integration/riva.rs"]
mod riva;
#[cfg(feature = "grpc-riva")]
#[path = "integration/riva_grpc.rs"]
mod riva_grpc;
#[cfg(feature = "grpc-sglang")]
#[path = "integration/sglang_grpc.rs"]
mod sglang_grpc;
#[path = "integration/template_contract.rs"]
mod template_contract;
#[cfg(feature = "grpc-vllm")]
#[path = "integration/vllm_grpc.rs"]
mod vllm_grpc;

#[path = "integration/endpoints_anthropic_messages.rs"]
mod endpoints_anthropic_messages;

#[path = "integration/endpoints_kserve.rs"]
mod endpoints_kserve;

#[path = "integration/endpoints_registry.rs"]
mod endpoints_registry;

#[path = "integration/endpoints_tier2.rs"]
mod endpoints_tier2;

#[path = "integration/endpoints_vllm_generate.rs"]
mod endpoints_vllm_generate;
