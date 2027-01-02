<!--
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# AIPerf Tests Directory

This directory contains multiple test suites for the AIPerf project, organized into multiple categories and supporting infrastructure.

## Directory Structure

The directory structure is as follows:

```
tests/
├── ci/
│   └── test_docs_end_to_end/
├── integration/
└── unit/
    └── ...
```

## Test Suites

### [`ci/`](ci/)
Tests for CI tooling scripts, such as the Python attribution generator. They are not part of `make test-ci`; run them with `pytest tests/ci`.

### [`integration/`](integration/)
End-to-end integration tests that verify complete workflows and interactions between components using real aiperf command lines. These tests are designed to run exclusively against the native `aiperf-mock-server` binary (`crates/mock-server/`; build it with `make build-mock`) and are executed on GitHub Actions. See [`integration/README.md`](integration/README.md) for detailed information.

### [`unit/`](unit/)
Unit tests for individual modules and components. The directory structure mirrors the [`src/aiperf/`](../src/aiperf/) directory as closely as possible, with each subdirectory containing tests for the corresponding source module.

