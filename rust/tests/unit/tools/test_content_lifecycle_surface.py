# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lifecycle encapsulation for the engine's content-server handoff.

``phase::execute::content_lifecycle`` exposes exactly the two lifecycle
functions the content-server handoff needs.
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def source(path):
    return (ROOT / path).read_text()


class ContentLifecycleSurface(unittest.TestCase):
    def test_content_lifecycle_exposes_only_the_two_public_lifecycle_functions(self):
        text = source("crates/engine/src/phase/execute/content_lifecycle.rs")
        public = re.findall(r"^pub(?:\([^)]*\))?\s+(?:async\s+)?fn\s+(\w+)", text, re.M)
        self.assertEqual(
            public, ["await_content_server_publication", "report_content_server_drain"]
        )
        for name in public:
            self.assertIn(f"pub async fn {name}", text)


if __name__ == "__main__":
    unittest.main()
