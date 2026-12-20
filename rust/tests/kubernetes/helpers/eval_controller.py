# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local-only provisioning for the native eval journey, never a shared cluster.

Requires an authorized Docker daemon, kind, kubectl, helm, openssl and skopeo.
When the daemon is outside this container, explicit approved API/registry TCP
relays preserve the original TLS identities without joining the Kind network.
Alternatively, an independently authorized trusted runner may already occupy an
explicit UUID-owned Docker bridge. The fixture verifies that ownership; it never
creates, joins or deletes the runner's bridge. These modes are mutually exclusive.
AIPERF_EXEC_BIN and AIPERF_TEST_HELPER identify the
fresh native executables; --k8s-aiperf-image identifies their fresh mixed
Python/native image, labelled org.opencontainers.image.revision=<source HEAD>.
No builds of Rust or Python dependencies, external publication, default context,
benchmark JobSet/Kueue install, or resource reuse occurs here.
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import os
import shutil
import sys
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from tests.kubernetes.helpers.cluster import ClusterConfig, KindBackend

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests/kubernetes/fixtures/eval_controller"
TASK_ID = "ordinary-live"
TASK_URL = "https://example.invalid/controller-tasks.git"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encoded(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()


def write_json(path: Path, value: object) -> Path:
    path.write_bytes(encoded(value))
    return path


def relay_address(value: str) -> tuple[str, int]:
    parsed = urlsplit(value if "://" in value else f"tcp://{value}")
    assert (
        parsed.scheme == "tcp"
        and parsed.hostname
        and parsed.port
        and not parsed.username
        and not parsed.password
        and not parsed.path
        and not parsed.query
        and not parsed.fragment
        and not any(character.isspace() for character in value)
    ), "test relay must be an explicitly approved TCP host:port"
    return parsed.hostname, parsed.port


class EvalKindBackend(KindBackend):
    def __init__(
        self, config: ClusterConfig, kind_config: Path, network: str | None = None
    ):
        super().__init__(config)
        self.kind_config = kind_config
        self.network = network

    def _base_create_cmd(self) -> list[str]:
        # Kind v0.33.0 (407a9675): create actions and kubeconfig export use
        # node.Command, not this container's route to the host API endpoint.
        # Its subprocess bypasses EvalKind.run; scope the network to this argv,
        # and never inherit an ambient experimental network in the relay mode.
        return [
            "env",
            "-u",
            "KIND_EXPERIMENTAL_DOCKER_NETWORK",
            *(
                [f"KIND_EXPERIMENTAL_DOCKER_NETWORK={self.network}"]
                if self.network
                else []
            ),
            *super()._base_create_cmd(),
            "--config",
            str(self.kind_config),
        ]


class RegistryRelay:
    """One CONNECT authority -> one approved TCP relay; TLS stays end-to-end."""

    def __init__(self, authority: str, relay: str):
        self.authority = authority
        self.address = relay_address(relay)
        self.server = None
        self.tasks = set()
        self.writers = set()
        self.is_closing = False

    async def start(self):
        self.server = await asyncio.start_server(
            self.accept,
            "127.0.0.1",
            0,
            limit=8192,
        )
        port = self.server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"

    def accept(self, reader, writer):
        if self.is_closing or len(self.tasks) >= 16:
            writer.close()
            return
        task = asyncio.create_task(self.forward(reader, writer))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def forward(self, reader, writer):
        self.writers.add(writer)
        upstream = None
        copies = []
        established = False
        try:
            header = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
            assert len(header) <= 8192
            lines = header.decode("ascii").split("\r\n")
            request = lines[0].split(" ")
            fields = [line.split(":", 1) for line in lines[1:-2]]
            if (
                request
                not in (
                    ["CONNECT", self.authority, "HTTP/1.1"],
                    ["CONNECT", self.authority, "HTTP/1.0"],
                )
                or any(len(field) != 2 for field in fields)
                or any(
                    key.lower() in {"authorization", "proxy-authorization"}
                    for key, _ in fields
                )
                or [value.strip() for key, value in fields if key.lower() == "host"]
                not in ([], [self.authority])
            ):
                writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                await writer.drain()
                return
            remote, upstream = await asyncio.wait_for(
                asyncio.open_connection(*self.address), 10
            )
            self.writers.add(upstream)
            # CONNECT headers are discarded, never sent to the registry/relay.
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await writer.drain()
            established = True

            async def copy(source, destination):
                while data := await source.read(65536):
                    destination.write(data)
                    await destination.drain()
                if destination.can_write_eof():
                    destination.write_eof()

            copies = [
                asyncio.create_task(copy(reader, upstream)),
                asyncio.create_task(copy(remote, writer)),
            ]
            await asyncio.wait_for(asyncio.gather(*copies), 600)
        except (
            AssertionError,
            UnicodeError,
            ValueError,
            OSError,
            TimeoutError,
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
        ):
            if not established:
                with suppress(OSError):
                    writer.write(
                        b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n"
                    )
                    await writer.drain()
        finally:
            for task in copies:
                task.cancel()
            await asyncio.gather(*copies, return_exceptions=True)
            for stream in (upstream, writer):
                if stream is not None:
                    stream.close()
                    with suppress(OSError, TimeoutError):
                        await asyncio.wait_for(stream.wait_closed(), 5)
                    self.writers.discard(stream)

    async def close(self):
        self.is_closing = True
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
        for writer in tuple(self.writers):
            writer.close()
        tasks = tuple(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@dataclass
class EvalKind:
    root: Path
    runtime_image: str
    api_relay: str | None = None
    registry_relay: str | None = None
    network_id: str | None = None
    network_owner: str | None = None
    client_id: str | None = None
    api_host_port: int = 58111
    registry_host_port: int = 58112
    name: str = field(default_factory=lambda: f"aiperfeval-{uuid.uuid4().hex[:12]}")
    sequence: int = 0
    containers: list[tuple[str, str]] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    namespaces: dict[str, str] = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    last_returncode: int | None = None

    def __post_init__(self):
        self.kubeconfig = self.root / "kubeconfig"
        self.context = f"kind-{self.name}"
        self.backend = KindBackend(
            ClusterConfig(name=self.name, kubeconfig=self.kubeconfig)
        )
        self.control = f"{self.name}-control"
        self.workload = f"{self.name}-tasks"
        self.operator = f"{self.name}-operator"
        internal = (self.network_id, self.network_owner, self.client_id)
        selected = any(value is not None for value in internal)
        assert not selected or all(internal), (
            "internal client requires exact network ID, owner and client container ID"
        )
        assert not selected or all(
            value is None for value in (self.api_relay, self.registry_relay)
        ), "internal client and approved relay modes are mutually exclusive"
        if self.network_id:
            for identity in (self.network_id, self.client_id):
                assert len(identity) == 64 and all(
                    character in "0123456789abcdef" for character in identity
                ), "internal client requires full Docker IDs, not names or prefixes"
        self.network_name = None
        self.api_hostname = None
        missing = [
            name
            for name in ("AIPERF_EXEC_BIN", "AIPERF_TEST_HELPER")
            if not os.environ.get(name)
        ]
        assert not missing, (
            f"fresh native journey prerequisites are missing: {', '.join(missing)}"
        )
        self.binary = Path(os.environ["AIPERF_EXEC_BIN"]).resolve(strict=True)
        self.helper_binary = Path(os.environ["AIPERF_TEST_HELPER"]).resolve(strict=True)
        assert bool(self.api_relay) == bool(self.registry_relay), (
            "supply both approved test relays or neither"
        )
        for relay in (self.api_relay, self.registry_relay):
            if relay:
                relay_address(relay)
        assert (
            1 <= self.api_host_port <= 65535 and 1 <= self.registry_host_port <= 65535
        )
        assert self.api_host_port != self.registry_host_port
        self.cluster_attempted = False
        self.node_id = None
        self.registry_proxy = None

    async def run(
        self,
        *args: str,
        input: bytes | None = None,
        check: bool = True,
        timeout: int = 300,
        registry_route: bool = False,
        sensitive_stdout: bool = False,
    ) -> bytes:
        self.sequence += 1
        prefix = self.root / f"command-{self.sequence:03d}"
        env = {**os.environ, "KUBECONFIG": str(self.kubeconfig)}
        bypass = [
            value
            for value in env.get("NO_PROXY", env.get("no_proxy", "")).split(",")
            if value
        ]
        bypass.extend(["127.0.0.1", "localhost"])
        if self.api_hostname:
            bypass.append(self.api_hostname)
        if self.api_relay:
            bypass.append(relay_address(self.api_relay)[0])
        if hasattr(self, "registry"):
            bypass.append(self.registry.split(":")[0])
        env.update(
            NO_PROXY=",".join(dict.fromkeys(bypass)),
            no_proxy=",".join(dict.fromkeys(bypass)),
        )
        if registry_route and self.registry_proxy is not None:
            # Only registry subprocesses get this one-authority proxy. Never
            # mutate os.environ, Kind's node environment or kube client routing.
            for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                env[name] = self.registry_proxy.url
            env.pop("ALL_PROXY", None)
            env.pop("all_proxy", None)
            env.update(NO_PROXY="", no_proxy="")
        proc = await asyncio.create_subprocess_exec(
            *map(str, args),
            stdin=asyncio.subprocess.PIPE
            if input is not None
            else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=ROOT,
        )
        stdout, stderr = b"", b""
        interrupted = None
        communication = asyncio.create_task(proc.communicate(input))
        try:
            stdout, stderr = await asyncio.wait_for(
                asyncio.shield(communication), timeout
            )
        except BaseException as error:
            interrupted = type(error).__name__
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.kill()
            # Shielding communicate retains pipe bytes already read when the
            # timeout fires. Reap/drain before recording and rethrowing.
            stdout, stderr = await communication
            raise
        finally:
            self.last_returncode = proc.returncode
            self.last_stderr = stderr
            prefix.with_suffix(".stdout").write_bytes(
                b"[redacted private kubeconfig]\n" if sensitive_stdout else stdout
            )
            prefix.with_suffix(".stderr").write_bytes(stderr)
            write_json(
                prefix.with_suffix(".json"),
                {
                    "argv": list(map(str, args)),
                    "exit": proc.returncode,
                    "interrupted": interrupted,
                },
            )
        if check:
            assert proc.returncode == 0, (
                f"{args[0]} failed ({proc.returncode}); {prefix}: {stderr.decode(errors='replace')}"
            )
        return stdout

    async def kube(self, namespace: str, *args: str, **kwargs) -> bytes:
        assert namespace in {self.control, self.workload, self.operator}, namespace
        return await self.run(
            "kubectl",
            "--kubeconfig",
            str(self.kubeconfig),
            "--context",
            self.context,
            "--namespace",
            namespace,
            *args,
            **kwargs,
        )

    async def get(self, namespace: str, kind: str, name: str | None = None) -> dict:
        args = ["get", kind, *([name] if name else []), "-o", "json"]
        return json.loads(await self.kube(namespace, *args))

    async def create(self, namespace: str, body: dict) -> dict:
        return json.loads(
            await self.kube(
                namespace, "create", "-f", "-", "-o", "json", input=encoded(body)
            )
        )

    async def cli(self, *args: str, check: bool = True) -> bytes:
        return await self.run(
            str(self.binary),
            *args,
            check=check,
            registry_route=args[:4] == ("kube", "eval", "inputs", "publish"),
        )

    def selection(self) -> list[str]:
        return [
            "--kubeconfig",
            str(self.kubeconfig),
            "--kube-context",
            self.context,
            "--namespace",
            self.control,
        ]

    async def pin(self, selector: str) -> str:
        await self.run("docker", "pull", selector, timeout=600)
        info = json.loads(await self.run("docker", "image", "inspect", selector))[0]
        digest = info["RepoDigests"][0]
        assert "@sha256:" in digest
        self.provenance.setdefault("baseImages", {})[selector] = digest
        return digest

    def check_internal_network(self, network: dict, client: dict):
        assert (
            network["Id"] == self.network_id
            and network["Driver"] == "bridge"
            and network["Name"] not in {"kind", "bridge", "host", "none"}
            and network.get("Labels", {}).get("aiperf-test-owner") == self.network_owner
        ), "internal client network identity or ownership differs"
        assert (
            client["Id"] == self.client_id
            and client["State"]["Running"]
            and client["Config"]["Hostname"] == os.uname().nodename
            and set(client["NetworkSettings"]["Networks"]) == {network["Name"]}
            and client["Config"].get("Labels", {}).get("aiperf-test-owner")
            == self.network_owner
            and client["NetworkSettings"]["Networks"][network["Name"]]["NetworkID"]
            == self.network_id
            and self.client_id in network["Containers"]
        ), "internal client is not the live owned runner on the selected network"
        assert not self.network_name or self.network_name == network["Name"], (
            "internal client network name changed"
        )

    def check_internal_kubeconfig(self, external: dict, internal: dict, node: dict):
        assert internal["current-context"] == self.context
        assert internal["contexts"] == external["contexts"]
        assert internal["users"] == external["users"], "Kind client credentials changed"
        (before,) = external["clusters"]
        (after,) = internal["clusters"]
        assert before["name"] == after["name"] == self.context
        connection = after["cluster"]
        endpoint = urlsplit(connection["server"])
        assert (
            endpoint.scheme == "https"
            and endpoint.hostname == node["Config"]["Hostname"]
            and endpoint.port == 6443
            and not endpoint.username
            and not endpoint.password
            and not endpoint.path
            and not endpoint.query
            and not endpoint.fragment
            and connection.get("certificate-authority-data")
            == before["cluster"]["certificate-authority-data"]
            and not connection.get("insecure-skip-tls-verify", False)
            and "tls-server-name" not in connection
            and "proxy-url" not in connection
        ), "internal kubeconfig must retain Kind's actual endpoint and CA identity"

    async def inspect_internal_network(self) -> dict:
        (network,) = json.loads(
            await self.run("docker", "network", "inspect", self.network_id)
        )
        (client,) = json.loads(await self.run("docker", "inspect", self.client_id))
        self.check_internal_network(network, client)
        # Kind selects by NAME and removes duplicate-name networks. Refuse any
        # ambiguity before it runs; registry operations can bind the exact ID.
        (named,) = json.loads(
            await self.run("docker", "network", "inspect", network["Name"])
        )
        assert named["Id"] == self.network_id, (
            "owned network name resolves to another ID"
        )
        return network

    async def setup(self):
        for tool in ("docker", "kind", "kubectl", "helm", "openssl", "skopeo"):
            assert shutil.which(tool), (
                f"required local Kind prerequisite is missing: {tool}"
            )
        source = (await self.run("git", "rev-parse", "HEAD")).decode().strip()
        dirty = await self.run(
            "git",
            "diff",
            "--name-only",
            "HEAD",
            "--",
            "crates",
            "src",
            "contracts",
            "Cargo.toml",
            "Cargo.lock",
            ".cargo",
            "deploy",
        )
        assert not dirty.strip(), (
            "commit runtime inputs before building the journey image"
        )
        info = json.loads(
            await self.run("docker", "image", "inspect", self.runtime_image)
        )[0]
        assert (
            info["Config"]["Labels"]["org.opencontainers.image.revision"] == source
        ), "runtime image is not from current committed source"
        self.provenance.update(
            venue=(
                "internal-bridge"
                if self.network_id
                else "approved-relay"
                if self.api_relay
                else "local-direct"
            ),
            imageStaging="daemon-to-in-venue-tls-registry",
            sourceSha=source,
            nativeSha256=sha256(self.binary.read_bytes()),
            helperSha256=sha256(self.helper_binary.read_bytes()),
            runtimeImageId=info["Id"],
        )
        # Extract rather than trust a tag or version string. No image process runs.
        extract = f"{self.name}-extract"
        container_id = (
            (
                await self.run(
                    "docker",
                    "create",
                    "--name",
                    extract,
                    "--label",
                    f"aiperf-test-owner={self.name}",
                    info["Id"],
                )
            )
            .decode()
            .strip()
        )
        self.containers.append((extract, container_id))
        image_binary = self.root / "image-aiperf"
        await self.run(
            "docker", "cp", f"{extract}:/opt/aiperf/venv/bin/aiperf", str(image_binary)
        )
        assert sha256(image_binary.read_bytes()) == self.provenance["nativeSha256"], (
            "image/native executable bytes differ"
        )
        if self.network_id:
            network = await self.inspect_internal_network()
            assert set(network["Containers"]) == {self.client_id}, (
                "internal client bridge must initially contain only the owned runner"
            )
            self.network_name = network["Name"]
            self.provenance["internalClient"] = {
                "networkId": self.network_id,
                "networkName": self.network_name,
                "owner": self.network_owner,
                "clientId": self.client_id,
            }
        node = await self.pin("kindest/node:v1.35.0")
        kind_config = write_json(
            self.root / "kind.yaml",
            {
                "apiVersion": "kind.x-k8s.io/v1alpha4",
                "kind": "Cluster",
                "networking": {
                    "apiServerAddress": "127.0.0.1",
                    "apiServerPort": self.api_host_port,
                },
                "nodes": [{"role": "control-plane"}],
            },
        )
        self.backend = EvalKindBackend(
            ClusterConfig(
                name=self.name,
                kubeconfig=self.kubeconfig,
                node_image=node,
                wait_timeout=0,
            ),
            kind_config,
            self.network_name,
        )
        assert not await self.backend.exists(), "never reuse a cluster"
        existing = json.loads(
            await self.run(
                "docker", "inspect", f"{self.name}-control-plane", check=False
            )
        )
        assert not existing, "never replace an existing node container"
        self.cluster_attempted = True
        await self.backend.create()
        (node_info,) = json.loads(
            await self.run("docker", "inspect", f"{self.name}-control-plane")
        )
        self.node_id = node_info["Id"]
        assert node_info["Config"]["Labels"]["io.x-k8s.kind.cluster"] == self.name
        if self.network_id:
            assert (
                node_info["NetworkSettings"]["Networks"][self.network_name]["NetworkID"]
                == self.network_id
            ), "Kind did not join the explicitly owned bridge"
            network = await self.inspect_internal_network()
            assert set(network["Containers"]) == {self.client_id, self.node_id}
        self.kubeconfig.chmod(0o600)
        configuration = yaml.safe_load(self.kubeconfig.read_bytes())
        assert [item["name"] for item in configuration["contexts"]] == [self.context]
        (cluster,) = configuration["clusters"]
        connection = cluster["cluster"]
        original = urlsplit(connection["server"])
        assert (
            original.scheme == "https"
            and original.hostname == "127.0.0.1"
            and original.port == self.api_host_port
        )
        assert connection.get("certificate-authority-data") and not connection.get(
            "insecure-skip-tls-verify", False
        )
        if self.network_id:
            internal = yaml.safe_load(
                await self.run(
                    "kind",
                    "get",
                    "kubeconfig",
                    "--name",
                    self.name,
                    "--internal",
                    sensitive_stdout=True,
                )
            )
            self.check_internal_kubeconfig(configuration, internal, node_info)
            configuration = internal
            (cluster,) = configuration["clusters"]
            connection = cluster["cluster"]
            self.api_hostname = urlsplit(connection["server"]).hostname
            self.kubeconfig.write_text(yaml.safe_dump(configuration))
            self.provenance["internalClient"]["apiServer"] = connection["server"]
        elif self.api_relay:
            host, port = relay_address(self.api_relay)
            endpoint = f"[{host}]" if ":" in host else host
            connection["server"] = f"https://{endpoint}:{port}"
            connection["tls-server-name"] = original.hostname
            # Only the dial endpoint changes: CA, client certificate/key and
            # TLS identity are retained byte-for-byte in this private file.
            self.kubeconfig.write_text(yaml.safe_dump(configuration))
            self.provenance["apiRelay"] = self.api_relay
        await self.kube(
            self.control,
            "wait",
            "nodes",
            "--all",
            "--for=condition=Ready",
            "--timeout=120s",
        )
        contexts = json.loads(
            await self.run(
                "kubectl",
                "--kubeconfig",
                str(self.kubeconfig),
                "--context",
                self.context,
                "--namespace",
                self.control,
                "config",
                "view",
                "-o",
                "json",
            )
        )
        assert [c["name"] for c in contexts["contexts"]] == [self.context]
        await self.setup_registry()
        runtime_tag = f"{self.name}-runtime:owned"
        await self.run("docker", "tag", info["Id"], runtime_tag)
        self.images.append(runtime_tag)
        self.controller_image, _, _ = await self.publish_image(
            runtime_tag, "controller"
        )
        await self.setup_task_images()
        for namespace in (self.control, self.workload, self.operator):
            body = {
                "apiVersion": "v1",
                "kind": "Namespace",
                "metadata": {
                    "name": namespace,
                    "labels": {"aiperf-test-owner": self.name},
                },
            }
            live = await self.create(namespace, body)
            self.namespaces[namespace] = live["metadata"]["uid"]
        await self.install_operator()
        await self.setup_slot()
        write_json(self.root / "provenance.json", self.provenance)

    async def setup_registry(self):
        registry_image = await self.pin("registry:2")
        network = (
            await self.inspect_internal_network()
            if self.network_id
            else json.loads(await self.run("docker", "network", "inspect", "kind"))[0]
        )
        subnet = next(
            ipaddress.ip_network(c["Subnet"])
            for c in network["IPAM"]["Config"]
            if ":" not in c["Subnet"]
        )
        used = {c["IPv4Address"].split("/")[0] for c in network["Containers"].values()}
        # Docker reserves this random, checked address on our unique container;
        # conflicts fail instead of reusing or changing another endpoint.
        offset = 10 + int(uuid.uuid4().hex[:8], 16) % (subnet.num_addresses - 20)
        ip = str(subnet.network_address + offset)
        assert ip not in used
        self.registry = f"{ip}:5000"
        self.ca = self.root / "ca.crt"
        key = self.root / "registry.key"
        await self.run(
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "2",
            "-keyout",
            str(key),
            "-out",
            str(self.ca),
            "-subj",
            "/CN=local-eval-only",
            "-addext",
            f"subjectAltName=IP:{ip}",
            "-addext",
            "basicConstraints=critical,CA:TRUE",
        )
        key.chmod(0o600)
        registry = f"{self.name}-registry"
        container_id = (
            (
                await self.run(
                    "docker",
                    "create",
                    "--name",
                    registry,
                    "--network",
                    self.network_id or "kind",
                    "--ip",
                    ip,
                    *(
                        []
                        if self.network_id
                        else ["--publish", f"127.0.0.1:{self.registry_host_port}:5000"]
                    ),
                    "--label",
                    f"aiperf-test-owner={self.name}",
                    "-e",
                    "REGISTRY_HTTP_TLS_CERTIFICATE=/tmp/ca.crt",
                    "-e",
                    "REGISTRY_HTTP_TLS_KEY=/tmp/registry.key",
                    registry_image,
                )
            )
            .decode()
            .strip()
        )
        self.containers.append((registry, container_id))
        for path in (self.ca, key):
            await self.run("docker", "cp", str(path), f"{registry}:/tmp/{path.name}")
        await self.run("docker", "start", registry)
        # First observation inspects both process liveness and startup diagnostics.
        logs = await self.run("docker", "logs", registry)
        logs += self.last_stderr
        (registry_info,) = json.loads(await self.run("docker", "inspect", registry))
        assert registry_info["State"]["Running"] and b"panic" not in logs.lower(), (
            "TLS registry did not start"
        )
        if self.network_id:
            attachment = registry_info["NetworkSettings"]["Networks"][self.network_name]
            assert attachment["NetworkID"] == self.network_id
            assert attachment["IPAddress"] == ip
            assert not registry_info["HostConfig"]["PortBindings"], (
                "internal registry must not publish a host port"
            )
            self.provenance["internalClient"]["registryId"] = container_id
        self.cert_dir = self.root / "registry-certs"
        self.cert_dir.mkdir()
        shutil.copyfile(self.ca, self.cert_dir / "ca.crt")
        self.authfile = write_json(self.root / "registry-auth.json", {"auths": {}})
        node = f"{self.name}-control-plane"
        cert_path = f"/etc/containerd/certs.d/{self.registry}"
        await self.run("docker", "exec", node, "mkdir", "-p", cert_path)
        await self.run("docker", "cp", str(self.ca), f"{node}:{cert_path}/ca.crt")
        hosts = self.root / "hosts.toml"
        hosts.write_text(
            f'server = "https://{self.registry}"\n[host."https://{self.registry}"]\ncapabilities = ["pull", "resolve"]\nca = "{cert_path}/ca.crt"\n'
        )
        await self.run("docker", "cp", str(hosts), f"{node}:{cert_path}/hosts.toml")
        self.provenance["localRegistry"] = self.registry
        if self.registry_relay:
            self.registry_proxy = RegistryRelay(self.registry, self.registry_relay)
            await self.registry_proxy.start()
            self.provenance["registryRelay"] = self.registry_relay

    async def publish_image(self, local: str, name: str) -> tuple[dict, str, str]:
        repository = f"{self.registry}/{self.name}/{name}"
        target = f"{repository}:owned"
        await self.run(
            "skopeo",
            "copy",
            "--authfile",
            str(self.authfile),
            "--dest-cert-dir",
            str(self.cert_dir),
            f"docker-daemon:{local}",
            f"docker://{target}",
            timeout=600,
            registry_route=True,
        )
        manifest = await self.run(
            "skopeo",
            "inspect",
            "--authfile",
            str(self.authfile),
            "--cert-dir",
            str(self.cert_dir),
            "--raw",
            f"docker://{target}",
            registry_route=True,
        )
        config_digest = json.loads(manifest)["config"]["digest"]
        # Read the exact blob bytes; a pretty-printed inspect response is not
        # a registry-config digest and must not become prepared metadata.
        config = await self.run(
            sys.executable,
            "-I",
            "-c",
            "import ssl,sys,urllib.request; "
            "opener=urllib.request.build_opener(urllib.request.ProxyHandler({'https':sys.argv[3]} if sys.argv[3] else {}), "
            "urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=sys.argv[1]))); "
            "response=opener.open(sys.argv[2],timeout=30); data=response.read(4194305); "
            "assert len(data)<=4194304; sys.stdout.buffer.write(data)",
            str(self.ca),
            f"https://{self.registry}/v2/{self.name}/{name}/blobs/{config_digest}",
            self.registry_proxy.url if self.registry_proxy is not None else "",
            registry_route=True,
        )
        parsed = json.loads(config)
        identity = {
            "schema": "aiperf.eval.registry-image/1",
            "repository": repository,
            "manifest_digest": f"sha256:{sha256(manifest)}",
            "config_digest": f"sha256:{sha256(config)}",
            "platform": {"os": parsed["os"], "architecture": parsed["architecture"]},
        }
        if parsed.get("variant"):
            identity["platform"]["variant"] = parsed["variant"]
        assert json.loads(manifest)["config"]["digest"] == identity["config_digest"]
        self.provenance.setdefault("images", {})[name] = identity
        return identity, manifest.decode(), config.decode()

    async def setup_task_images(self):
        self.task = self.root / "tasks-repository/tasks" / TASK_ID
        shutil.copytree(
            FIXTURE, self.task, ignore=shutil.ignore_patterns("model.py", "__pycache__")
        )
        base = await self.pin("alpine:3.20")
        dockerfile = self.task / "environment/Dockerfile"
        dockerfile.write_text(
            dockerfile.read_text().replace("FROM alpine:3.20", f"FROM {base}")
        )
        task_tag = f"{self.name}-task:owned"
        await self.run(
            "docker",
            "build",
            "--label",
            f"aiperf-test-owner={self.name}",
            "-t",
            task_tag,
            str(dockerfile.parent),
            timeout=600,
        )
        self.images.append(task_tag)
        (
            self.task_image,
            self.task_manifest,
            self.task_config,
        ) = await self.publish_image(task_tag, "task")
        helper = self.root / "helper-image"
        helper.mkdir()
        shutil.copyfile(self.helper_binary, helper / "command-authority")
        (helper / "Dockerfile").write_text(
            "FROM scratch\nCOPY --chmod=0755 command-authority /command-authority\n"
        )
        helper_tag = f"{self.name}-helper:owned"
        await self.run("docker", "build", "-t", helper_tag, str(helper))
        self.images.append(helper_tag)
        helper_image, _, _ = await self.publish_image(helper_tag, "helper")
        self.helper = {
            "image": helper_image,
            "binary_sha256": self.provenance["helperSha256"],
        }

    async def install_operator(self):
        values = {
            "fullnameOverride": "eval-operator",
            "image": {"repository": "replaced", "tag": "owned"},
            "storage": {"enabled": False},
            "dashboard": {"enabled": False},
            "tests": {"enabled": False},
            "operator": {
                "id": self.name,
                "watchNamespaces": [self.control],
                "env": {"monitorInterval": "1.0", "monitorInitialDelay": "1.0"},
            },
            "kueue": {"createQueues": False, "defaultQueueName": ""},
            "eval": {
                "slots": [
                    {
                        "name": "slot",
                        "controlNamespace": self.control,
                        "workloadNamespace": self.workload,
                        "submissionNamespaces": [self.control],
                        "pvcName": "state",
                        "leaseName": "writer",
                        "progressName": "progress",
                        "controllerServiceAccount": "controller",
                    }
                ]
            },
        }
        path = write_json(self.root / "helm-values.json", values)
        rendered = await self.run(
            "helm",
            "template",
            self.name,
            str(ROOT / "deploy/helm/aiperf-operator"),
            "--namespace",
            self.operator,
            "--values",
            str(path),
        )
        objects = [body for body in yaml.safe_load_all(rendered) if body]
        for body in objects:
            if body["kind"] == "Deployment":
                for container in body["spec"]["template"]["spec"]["containers"]:
                    container["image"] = self.image_reference(self.controller_image)
            namespace = body["metadata"].get("namespace", self.operator)
            assert namespace in {self.control, self.workload, self.operator}
            await self.kube(namespace, "apply", "-f", "-", input=encoded(body))
        await self.kube(
            self.operator,
            "rollout",
            "status",
            "deployment/eval-operator",
            "--timeout=180s",
        )

    @staticmethod
    def image_reference(image: dict) -> str:
        return f"{image['repository']}@{image['manifest_digest']}"

    async def setup_slot(self):
        # Static local PV avoids adding a storage provisioner. Only this Kind
        # node owns the directory; deleting the owned cluster removes its data.
        pv = f"{self.name}-state"
        state_path = f"/var/local/{self.name}"
        await self.run(
            "docker", "exec", f"{self.name}-control-plane", "mkdir", "-p", state_path
        )
        await self.run(
            "docker",
            "exec",
            f"{self.name}-control-plane",
            "chown",
            "1000:1000",
            state_path,
        )
        await self.run(
            "docker", "exec", f"{self.name}-control-plane", "chmod", "0700", state_path
        )
        await self.create(
            self.control,
            {
                "apiVersion": "v1",
                "kind": "PersistentVolume",
                "metadata": {"name": pv},
                "spec": {
                    "capacity": {"storage": "1Gi"},
                    "accessModes": ["ReadWriteOnce"],
                    "storageClassName": "",
                    "persistentVolumeReclaimPolicy": "Retain",
                    "claimRef": {"namespace": self.control, "name": "state"},
                    "hostPath": {
                        "path": f"/var/local/{self.name}",
                        "type": "DirectoryOrCreate",
                    },
                },
            },
        )
        await self.create(
            self.control,
            {
                "apiVersion": "v1",
                "kind": "PersistentVolumeClaim",
                "metadata": {"name": "state", "namespace": self.control},
                "spec": {
                    "accessModes": ["ReadWriteOnce"],
                    "storageClassName": "",
                    "volumeName": pv,
                    "resources": {"requests": {"storage": "1Gi"}},
                },
            },
        )
        await self.kube(
            self.control,
            "wait",
            "pvc/state",
            "--for=jsonpath={.status.phase}=Bound",
            "--timeout=60s",
        )
        pvc = await self.get(self.control, "pvc", "state")
        await self.create(
            self.control,
            {
                "apiVersion": "v1",
                "kind": "Secret",
                "metadata": {"name": "registry-ca", "namespace": self.control},
                "stringData": {"ca.crt": self.ca.read_text()},
            },
        )
        self.capacity = {
            "pods": 2,
            "cpuMillis": 4000,
            "memoryBytes": 8 << 30,
            "storageBytes": 32 << 30,
        }
        self.access = {
            "registryOrigin": f"https://{self.registry}",
            "ca": {"secretName": "registry-ca", "secretKey": "ca.crt"},
        }
        self.slot = {
            "schema": "aiperf.eval.allocation-slot/1",
            "name": "slot",
            "controlNamespace": {
                "name": self.control,
                "uid": self.namespaces[self.control],
            },
            "workloadNamespace": {
                "name": self.workload,
                "uid": self.namespaces[self.workload],
            },
            "pvc": {"name": "state", "uid": pvc["metadata"]["uid"]},
            "controllerServiceAccount": "controller",
            "leaseName": "writer",
            "progressName": "progress",
            "controllerImage": self.controller_image,
            "helper": self.helper,
            "taskCapacity": self.capacity,
            "credentials": [],
            "registryAccess": [self.access],
            "results": {
                "url": f"http://eval-operator.{self.operator}.svc:8081",
                "audience": "aiperf-results",
            },
        }
        # Rust's DTO serializer preserves declaration order; nested image DTOs
        # above follow the owning serializer's field order as well.
        self.slot_sha = sha256(encoded(self.slot))
        self.slot_cm = await self.create(
            self.control,
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {"name": "slot", "namespace": self.control},
                "immutable": True,
                "data": {"slot.json": encoded(self.slot).decode()},
            },
        )
        claim = {
            "schema": "aiperf.eval.allocation-claim/1",
            "slotSha256": self.slot_sha,
            "ownerUid": None,
            "writerEpoch": 0,
        }
        await self.create(
            self.control,
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {
                    "name": f"ae-{self.slot_sha[:32]}-claim",
                    "namespace": self.control,
                },
                "data": {"claim.json": encoded(claim).decode()},
            },
        )

    async def close(self):
        # Never adopt an ambient context or delete foreign namespaces. The only
        # cluster this object can delete is its fresh UUID-named Kind cluster.
        try:
            if self.cluster_attempted:
                nodes = json.loads(
                    await self.run(
                        "docker", "inspect", f"{self.name}-control-plane", check=False
                    )
                )
                if nodes:
                    (node,) = nodes
                    assert (
                        node["Config"]["Labels"]["io.x-k8s.kind.cluster"] == self.name
                    )
                    assert self.node_id is None or node["Id"] == self.node_id
                    try:
                        for namespace, uid in self.namespaces.items():
                            live = await self.get(namespace, "namespace", namespace)
                            assert live["metadata"]["uid"] == uid
                            for kind in ("pods", "configmaps", "aiperfevals"):
                                await self.kube(
                                    namespace, "get", kind, "-o", "json", check=False
                                )
                    finally:
                        await self.backend.delete()
        finally:
            if self.registry_proxy is not None:
                await self.registry_proxy.close()
            for name, container_id in reversed(self.containers):
                info = json.loads(await self.run("docker", "inspect", container_id))[0]
                assert (
                    info["Name"] == f"/{name}"
                    and info["Config"]["Labels"]["aiperf-test-owner"] == self.name
                )
                await self.run("docker", "rm", "--force", container_id)
            for name in self.images:
                await self.run("docker", "image", "rm", name, check=False)
