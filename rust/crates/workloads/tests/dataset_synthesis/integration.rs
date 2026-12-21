// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/video_encoder.rs"]
mod video_encoder;

#[path = "integration/audio_generator_errors.rs"]
mod audio_generator_errors;
