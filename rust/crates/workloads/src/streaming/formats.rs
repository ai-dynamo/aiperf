// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compiled streaming dataset format implementations.
//!
//! Each format is gated on the Cargo features its readers need, so a build that
//! drops those dependencies also drops the format from the registry inventory
//! instead of failing at selection time. The formats register into
//! `crate::streaming::declaration` through `linkme`, so a composition root that
//! wants them in the builtin inventory must link this crate.

/// Baseten literal-prompt Parquet trace decoding requires the Arrow/Parquet readers.
pub mod baseten;
pub mod streaming_dynamo;
pub mod synthesis;

// `synthesis` binds the run's resolved tokenizer and receipt, and normal
// `streaming_dynamo`/event-time Baseten shapes bind runtime authority. Those
// remain composition-root factories; static declarations cover replay shapes.
