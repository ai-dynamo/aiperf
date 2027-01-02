# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Config-v2 Schema

`aiperf-config.schema.json` is the external JSON Schema for Config-v2 YAML
authoring. The native Rust CLI owns parsing, defaults, and validation; this
contract remains available for editor integration and external tooling.

Use this URL in a YAML-language-server header (the raw-content form — the
`/blob/` file-view URL serves HTML, which a YAML language server cannot
parse, even once the schema exists upstream):

```yaml
# yaml-language-server: $schema=https://raw.githubusercontent.com/ai-dynamo/aiperf/main/rust/contracts/config/v2/aiperf-config.schema.json
```

The URL points at this schema's published path in `ai-dynamo/aiperf`.

## Worker-group policy validation

The `runtime.workerGroups` integer schema has `minimum: 1` but no maximum.
The supported `1..=1024` topology is a **code-only semantic policy** enforced
by native validation, including Kubernetes materialization before replica
derivation. Schema/editor success or API-server schema-only validation is not
proof that a count such as 2048 can run; use `aiperf config validate` or
`aiperf kube validate` for semantic admission.

The generated schema and the AIPerfJob/AIPerfSweep CRDs declare `minimum: 1`
with no maximum, so schema-only validation can accept a count that native
validation rejects.

## Regeneration

The benchmark root of `$defs.BenchmarkConfig` is generated from the canonical
option declarations in `crates/aiperf/tests/integration/config_schema_codegen.rs`: the key set, schema spellings, and
`required` set derive from the declaration-generated decode walk, and the
emission order is the declared `BENCHMARK_ROOT_ORDER` carry. The surrounding
envelope and the per-property payload fragments are carried verbatim from
`crates/aiperf/config-schema/`. The codegen gate regenerates the document and
byte-compares it against this artifact:

```bash
make check-config-schema
```

After a deliberate declaration, emission-order, or fragment change, re-bless
the artifact and review the diff before committing:

```bash
make generate-config-schema
```

Never hand-edit the artifact: a byte the generator does not produce fails the
gate. The edit procedure is: change the declaration, the `BENCHMARK_ROOT_ORDER`
entry, and/or the fragment under `crates/aiperf/config-schema/benchmark/`,
re-bless, review the artifact diff, commit them together.
