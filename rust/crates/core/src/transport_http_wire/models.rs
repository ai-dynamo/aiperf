// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP transport data models.

pub mod request;

pub use request::{BodyEncoding, HttpVersion, RequestConfig, StreamFraming};
