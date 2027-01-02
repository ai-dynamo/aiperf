# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AIPerf code generation and documentation tools.

This package contains tools for generating plot manifest schemas and
environment-variable documentation.

Usage:
    ./tools/generate_plot_schema.py
    ./tools/rust_env_docs.py
"""

from tools._core import (
    # Constants
    CONSTRAINT_SYMBOLS,
    # Error classes
    CLIExtractionError,
    GeneratedFile,
    # Generator infrastructure
    Generator,
    GeneratorError,
    GeneratorResult,
    ParseError,
    SchemaGenerationError,
    YAMLLoadError,
    # Console output
    console,
    error_console,
    main,
    md_frontmatter,
    # Text utilities
    normalize_text,
    print_error,
    print_generated,
    print_out_of_date,
    print_section,
    print_step,
    print_up_to_date,
    print_warning,
    run,
    # File utilities
    write_if_changed,
)

__all__ = [
    # Constants
    "CONSTRAINT_SYMBOLS",
    "md_frontmatter",
    # Error classes
    "CLIExtractionError",
    "GeneratorError",
    "ParseError",
    "SchemaGenerationError",
    "YAMLLoadError",
    # Console output
    "console",
    "error_console",
    "print_error",
    "print_generated",
    "print_out_of_date",
    "print_section",
    "print_step",
    "print_up_to_date",
    "print_warning",
    # File utilities
    "write_if_changed",
    # Text utilities
    "normalize_text",
    # Generator infrastructure
    "Generator",
    "GeneratedFile",
    "GeneratorResult",
    "main",
    "run",
]
