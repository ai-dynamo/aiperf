# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write controlled WEKA-schema chain fixtures, not samples of the public corpus.

AWS-only recipe: python3 -I controlled_fixtures.py NEW_EMPTY_OUTPUT_DIRECTORY
Run each file through the unchanged production WEKA compiler with seed 1234.
"""

import hashlib
import json
import sys
from pathlib import Path


def fixture(turns):
    return {
        "id": f"controlled-weka-chain-{turns}",
        "models": ["m"],
        "block_size": 16,
        "hash_id_scope": "global",
        "requests": [
            {
                "t": turn - 1,
                "type": "n",
                "model": "m",
                "in": 32 * turn,
                "out": 16,
                "hash_ids": list(range(1, 2 * turn + 1)),
            }
            for turn in range(1, turns + 1)
        ],
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: controlled_fixtures.py NEW_EMPTY_OUTPUT_DIRECTORY")
    directory = Path(sys.argv[1])
    directory.mkdir(exist_ok=False)
    manifest = {
        "scope": "controlled WEKA-schema linear chains, no resets/subagents; not public-corpus coverage",
        "shape": "32-token cumulative increment; 16-token recorded output; block_size 16; global consecutive hash IDs",
        "compiler_configuration": {
            "content_root_seed": 1234,
            "prompt_corpus": "coding",
        },
        "files": [],
    }
    for turns in (1, 10, 50, 100):
        data = (json.dumps(fixture(turns), separators=(",", ":")) + "\n").encode()
        path = directory / f"chain-{turns}.jsonl"
        with path.open("xb") as output:
            output.write(data)
        manifest["files"].append(
            {
                "file": path.name,
                "turns": turns,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    with (directory / "manifest.json").open("x") as output:
        json.dump(manifest, output, indent=2)
        output.write("\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
