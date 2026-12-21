// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Input-authoring libraries: the dataset synthesis the `aiperf synthesize`
//! command drives. The commands themselves, their option owners and the clap
//! surface live in the `aiperf` binary's `tools` module; nothing here parses a
//! command line or writes a run directory on its own.

pub mod synthesize;
