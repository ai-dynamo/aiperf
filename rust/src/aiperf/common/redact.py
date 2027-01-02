# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The credential-redaction placeholder shared with the native binary.

Credential redaction itself is native: the core crate's
``model::exchange::redact`` module owns diagnostic-string redaction and
the kube crate's ``runs_index::redact`` module owns endpoint-spec, URL, and
header redaction. Python only recognizes the placeholder in persisted artifacts.
"""

REDACTED_VALUE = "<redacted>"
