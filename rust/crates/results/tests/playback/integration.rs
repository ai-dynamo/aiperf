// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/capture_seam.rs"]
mod capture_seam;
#[path = "integration/decoder_rejections.rs"]
mod decoder_rejections;
#[path = "integration/redaction_audit.rs"]
mod redaction_audit;
#[path = "integration/render_fidelity.rs"]
mod render_fidelity;
#[path = "integration/write_integrity.rs"]
mod write_integrity;
