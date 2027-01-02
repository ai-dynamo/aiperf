// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::grpc_protocols::vllm::VLLM_FILE_DESCRIPTOR_SET;
use sha2::{Digest, Sha256};

const REVISION: &str = "e30bf70c5dfb90fd9b31a8f4692b49df9b223704";
const DESCRIPTOR_SHA256: &str = "43c883fc578367362b3850c748aeda23adb10f33c972a2c0a3486d12e0d2ee4a";
const SCHEMAS: [(&str, &str, &str); 2] = [
    (
        "control.proto",
        "https://raw.githubusercontent.com/vllm-project/vllm/e30bf70c5dfb90fd9b31a8f4692b49df9b223704/rust/proto/control.proto",
        "219297a28bc59092f7eeb89be2e1e423f6efc6a837ed6d8159afaa17a04604d8",
    ),
    (
        "inference.proto",
        "https://raw.githubusercontent.com/vllm-project/vllm/e30bf70c5dfb90fd9b31a8f4692b49df9b223704/rust/proto/inference.proto",
        "8ccf86bcaa66588008716a43f7eeb073fdf07cb9c77f8b0c41e502ddb8b339c1",
    ),
];

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
fn upstream_vllm_protobuf_sources_and_complete_descriptor_match_pins() {
    let provenance = std::fs::read_to_string(format!(
        "{}/proto/vllm/upstream.toml",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("the vendored vLLM protobuf sources must retain their upstream provenance");

    assert!(provenance.contains("repository = \"https://github.com/vllm-project/vllm\""));
    assert!(provenance.contains(&format!("revision = \"{REVISION}\"")));
    assert!(provenance.contains(&format!("descriptor_sha256 = \"{DESCRIPTOR_SHA256}\"")));

    for (path, source, expected_sha256) in SCHEMAS {
        assert!(provenance.contains(source), "missing source URL for {path}");
        assert!(
            provenance.contains(expected_sha256),
            "missing source hash for {path}"
        );
        let source = std::fs::read(format!("{}/proto/vllm/{path}", env!("CARGO_MANIFEST_DIR")))
            .expect("vendored vLLM protobuf source");
        assert_eq!(sha256(&source), expected_sha256, "schema drift in {path}");
    }

    assert_eq!(
        sha256(VLLM_FILE_DESCRIPTOR_SET),
        DESCRIPTOR_SHA256,
        "complete vLLM FileDescriptorSet drifted"
    );
}
