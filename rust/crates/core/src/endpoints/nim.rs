// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! NVIDIA NIM endpoint dialects.

use serde_json::{Map, Value, json};

use crate::endpoints::config::RawEndpointConfig;
use crate::endpoints::contract::Endpoint;
use crate::endpoints::models::{
    EndpointError, EndpointResult, ExtractedPayload, ParsedResponse, RequestInfo, ResponseData,
    ServerResponse,
};
use crate::endpoints::openai::{parse_embeddings_response, turn_texts};
use crate::endpoints::registry::{
    PreparedEndpointBehavior, PreparedRequest, format_legacy_payload,
};
use crate::segment_store::body_plan::BodyPlan;

mod embeddings;
mod image_retrieval;

pub use embeddings::NimEmbeddingsEndpoint;
pub use image_retrieval::ImageRetrievalEndpoint;
