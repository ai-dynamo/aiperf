// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites for the rich console port.
//!
//! [`console_goldens`] replays every oracle-captured console golden through the
//! native renderer. It is the enforcement point for the console-parity claim:
//! without it the goldens are inert fixtures and a renderer regression ships
//! unnoticed.

#[path = "integration/console_goldens.rs"]
mod console_goldens;
