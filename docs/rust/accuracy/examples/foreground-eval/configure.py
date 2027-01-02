# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate foreground eval examples from explicit local inputs; never run or push."""

import argparse
import hashlib
import json
import os
import stat
from pathlib import Path


def read_bytes(path, limit=16 * 1024 * 1024):
    def no_follow(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    with open(path, "rb", opener=no_follow) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("input must be a regular file")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("input exceeds byte limit")
    return data


def read_json(path):
    return json.loads(read_bytes(path))


def image(repository, manifest_path, config_path):
    manifest_bytes = read_bytes(manifest_path, 4 * 1024 * 1024)
    config_bytes = read_bytes(config_path, 4 * 1024 * 1024)
    manifest = json.loads(manifest_bytes)
    config = json.loads(config_bytes)

    def digest(data):
        return "sha256:" + hashlib.sha256(data).hexdigest()

    descriptor = manifest.get("config") if isinstance(manifest, dict) else None
    if (
        not isinstance(manifest, dict)
        or not isinstance(config, dict)
        or not isinstance(descriptor, dict)
        or manifest.get("schemaVersion") != 2
        or manifest.get("mediaType")
        not in (
            "application/vnd.oci.image.manifest.v1+json",
            "application/vnd.docker.distribution.manifest.v2+json",
        )
        or "manifests" in manifest
        or not isinstance(manifest.get("layers"), list)
        or descriptor.get("digest") != digest(config_bytes)
        or descriptor.get("size") != len(config_bytes)
        or not all(isinstance(config.get(key), str) for key in ("os", "architecture"))
    ):
        raise ValueError(
            "need original matching platform manifest/config bytes, not an index"
        )
    platform = {key: config[key] for key in ("os", "architecture")}
    if "variant" in config:
        platform["variant"] = config["variant"]
    identity = {
        "schema": "aiperf.eval.registry-image/1",
        "repository": repository,
        "manifest_digest": digest(manifest_bytes),
        "config_digest": digest(config_bytes),
        "platform": platform,
    }
    return identity, manifest_bytes.decode("utf-8"), config_bytes.decode("utf-8")


def write_json(path, value):
    with open(path, "x", encoding="utf-8") as stream:
        os.chmod(path, 0o600)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument(
        "--repositories",
        type=Path,
        required=True,
        help="JSON map of exact locked repository URLs to existing local paths",
    )
    parser.add_argument(
        "--task-image",
        nargs=4,
        action="append",
        required=True,
        metavar=("TASK", "REPOSITORY", "MANIFEST", "CONFIG"),
    )
    parser.add_argument(
        "--helper-image",
        nargs=3,
        required=True,
        metavar=("REPOSITORY", "MANIFEST", "CONFIG"),
    )
    parser.add_argument("--helper-binary", type=Path, required=True)
    parser.add_argument("--context", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--api-key-env", help="Environment variable NAME only; value is never read"
    )
    parser.add_argument("--max-source-bytes", type=int, required=True)
    parser.add_argument("--max-source-entries", type=int, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New private directory; never overwritten",
    )
    args = parser.parse_args()
    if min(args.max_source_bytes, args.max_source_entries) <= 0:
        parser.error("source ceilings must be positive and cover the entire lock")
    lock = read_json(args.lock)
    if lock["schema"] != "harbor-dataset-lock-v1":
        parser.error(
            "this example accepts an executable harbor-dataset-lock-v1 lock only"
        )
    members = {member["name"]: member for member in lock["members"]}
    repositories = {
        url: str(Path(path).resolve(strict=True))
        for url, path in read_json(args.repositories).items()
    }
    entries = []
    selected = []
    for task, repository, manifest_path, config_path in args.task_image:
        if task in selected:
            parser.error("each selected task must have exactly one task-image binding")
        if task not in members:
            parser.error(f"selected task is not in the lock: {task}")
        member = members[task]
        try:
            identity, manifest, config = image(repository, manifest_path, config_path)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        entries.append(
            {
                "task": task,
                "source_digest": member["source_digest"],
                "normalized_package_digest": member["normalized_package_digest"],
                "image": identity,
                "manifest_json": manifest,
                "config_json": config,
            }
        )
        selected.append(task)
    try:
        helper, _, _ = image(*args.helper_image)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    helper = {
        "image": helper,
        "binary_sha256": hashlib.sha256(
            read_bytes(args.helper_binary, 64 * 1024 * 1024)
        ).hexdigest(),
    }
    profile = {
        "type": "chat",
        "urls": [args.url],
        "model": args.model,
        "streaming": True,
    }
    if args.api_key_env:
        profile["api_key_env"] = args.api_key_env
    args.output.mkdir(mode=0o700, parents=False, exist_ok=False)
    output = args.output.resolve()
    write_json(
        output / "prepared-images.json",
        {
            "schema": "aiperf.eval.prepared-registry-images/1",
            "entries": entries,
        },
    )
    for backend in ("docker", "kubernetes"):
        for mode in ("fresh", "in_place"):
            for shape in ("task", "suite"):
                sandbox = {
                    "backend": backend,
                    "verify": mode,
                    "verifier_egress": "authored",
                }
                if backend == "docker":
                    sandbox["image_ledger"] = str(output / "images.jsonl")
                else:
                    sandbox["kubernetes"] = {
                        "context": args.context,
                        "namespace": args.namespace,
                        "helper": helper,
                        "prepared_images": str(output / "prepared-images.json"),
                    }
                config = {
                    "schema": "aiperf.eval/2",
                    "dataset": {
                        "kind": "harbor",
                        "lock": str(args.lock.resolve(strict=True)),
                        "repositories": repositories,
                        "fetch": False,
                        "max_source_bytes": args.max_source_bytes,
                        "max_source_entries": args.max_source_entries,
                        "tasks": selected[:1] if shape == "task" else selected,
                    },
                    "endpoint_profiles": {"model": profile},
                    "agent": {
                        "kind": "native",
                        "preset": "aiperf-shell-v1",
                        "sampling": {"temperature": None, "max_output_tokens": None},
                    },
                    "sandbox": sandbox,
                    "capture": {"raw": True},
                }
                if shape == "suite":
                    config["run"] = {
                        "repetitions": 1,
                        "seed": 0,
                        "concurrency": {"trials": 1, "verifiers": 1, "docker_ops": 1},
                        "budgets": {"policy": "ready_v2"},
                    }
                write_json(output / f"{backend}-{mode}-{shape}.json", config)
    print(output)


if __name__ == "__main__":
    main()
