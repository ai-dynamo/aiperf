# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic grader: fetches its pinned dependency from PyPI, then grades."""

import hashlib
import re
import sys
import urllib.request

WHEEL = "six-1.16.0-py2.py3-none-any.whl"
SHA256 = "8abb2f1d86890a2dfb989f9a77cfcfd3e47c2a354b01111771326f8aa26e0254"


def fetch(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read()


try:
    index = fetch("https://pypi.org/simple/six/").decode()
    link = re.search(
        r'href="([^"#]*/' + re.escape(WHEEL) + r")#sha256=" + SHA256 + '"', index
    )
    if link is None:
        print("aiperf-fixture: the grader dependency is not in the PyPI index")
        sys.exit(1)
    wheel = fetch(link.group(1))
except OSError as error:
    print(f"aiperf-fixture: fetching the grader dependency from PyPI failed: {error}")
    sys.exit(1)
if hashlib.sha256(wheel).hexdigest() != SHA256:
    print("aiperf-fixture: the grader dependency digest does not match")
    sys.exit(1)
path = "/tmp/" + WHEEL
with open(path, "wb") as target:
    target.write(wheel)
sys.path[:0] = [path, "/testbed"]
import app  # noqa: E402
import six  # noqa: E402

print(f"aiperf-fixture: grader dependency six {six.__version__} fetched from PyPI")
sys.exit(0 if app.answer() == 42 else 1)
