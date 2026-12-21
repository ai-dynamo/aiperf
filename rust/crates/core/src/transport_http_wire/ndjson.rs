// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! NDJSON streaming support (Ollama's `/api/generate`, `/api/chat` framing).

pub mod reader;

pub use reader::{read_ndjson_as_sse, read_ndjson_as_sse_with_handler};
