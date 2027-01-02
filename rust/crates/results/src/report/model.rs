// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The exporter registry: the [`exporter::Exporter`] trait, its
//! `EXPORTER_REGISTRATIONS` slice and the exporter registry names. The report
//! vocabulary an exporter reads (`ExportConfig`, `ReportView` and the
//! projections) belongs to `aiperf_core::model::report`.

pub mod exporter;
