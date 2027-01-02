<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Public dataset catalog contract (v1)

`catalog.yaml` is the **single hand-edited source of truth** for AIPerf's
public-dataset catalogs. Everything else is generated or checked against it:

| Artifact | Role |
| --- | --- |
| `crates/core/resources/public_datasets.yaml` | Native embedded catalog, generated from the manifest. Never hand-edit. |
| `oracle-registry-snapshot.yaml` | Byte-exact extraction of the pinned Python AIPerf `public_dataset_loader` registry block (from `ai-dynamo/aiperf`), plus a provenance header carrying the pin **and every recorded local coordinate patch**. Hand-updated by re-extraction on a pin bump, and in lockstep with the manifest's oracle projection when a recorded divergence is corrected (see the `aimo*` coordinates entry in the snapshot's provenance header). |
| `blazedit-prompt-golden.json` | Blazedit template and emitted-prompt fixture. `oracle_revision` records the behavior/source revision; `catalog_pin` records the catalog registry pin. The Blazedit template is identical at both revisions, so these independently versioned pins are intentional and are not drift. |

The snapshot is a pinned extraction **with recorded local patches**, not an
unmodified copy of the pinned revision. The parity gate proves that the manifest
and the snapshot agree with each other; it does not prove that the snapshot body
equals upstream at the pin. Every divergence from upstream is listed in the
snapshot's provenance header, so a reader can
tell an unpatched extraction from a patched one without diffing against
Python AIPerf.

## Regeneration

```bash
make generate-public-dataset-catalogs   # rewrite the native catalog atomically
make check-public-dataset-catalogs      # fail on any drift (what CI runs)
```

The check fails when:

- the manifest does not parse or violates the schema/validation rules below;
- the generated native catalog differs in any byte from the committed
  `crates/core/resources/public_datasets.yaml` (manifest edited without
  regenerating, or the generated file hand-edited);
- the generated oracle registry block differs in any byte from the snapshot
  body (manifest oracle projection edited without a pin bump, or the snapshot
  hand-edited);
- the manifest's `oracle.pin` disagrees with the snapshot header's pin.

## Manifest schema (`aiperf.public-datasets/v1`)

Top level:

- `schema` — must be exactly `"aiperf.public-datasets/v1"`.
- `oracle.pin` — full ai-dynamo/aiperf commit the oracle projection is
  synchronized against. Must equal the snapshot header pin. Spell it
  double-quoted (`pin: "<sha>"`); the pin-agreement check matches that
  spelling.
- `oracle.order` — emission order of the oracle registry block. Must list
  every entry carrying an `oracle:` block exactly once.
- `oracle.banners` — comment banners inside the oracle block, each anchored
  `before:` an entry key, `lines:` without the leading `# `.
- `sections` — native catalog layout: section `header` comment lines (without
  the leading `# `) plus the ordered `keys` of each section. Must list every
  entry that is not `native: false` exactly once, in emission order.
- `entries` — one mapping per catalog key. Keys must already be in normal
  form (lowercase, `-` → `_`); the generator fails closed otherwise, matching
  the native catalog's startup invariant.

Per entry:

- `format`, `source`, `options`, `streaming`, `entries_first`, `has_timing`,
  `full_pass_by_default` — the native `PublicMeta` fields, emitted in that
  order. `full_pass_by_default` is emitted only when `true`. `source.type` is
  `hugging_face` (`dataset`/`subset`/`split`, optional `revision` pin),
  `hugging_face_file` (`dataset`/`path_template`, optional `revision`: exactly
  one repository file, named by filling the template's single `{subset}`
  placeholder with the authored `--hf-subset`/`hf_subset`; the resolved run
  carries `{type, dataset, path[, revision]}`), or `url` (`url`).
  `has_timing` is emitted only when `true`.
- `session_planned: true` — the loader plans its own selection per session
  from a manifest (`h_cua_perf`): the runtime derives no `max_conversations`
  option and no row cap for it (a row cap could cut a session
  mid-trajectory). Emitted only when `true`.
- `comment` — optional two-space-indented comment lines under the entry key.
- `leading_comment` — optional column-0 comment block before the entry.
- `packed: true` — emit the entry with no blank line after the previous one
  (the SPEED-Bench throughput matrix's house style). Not allowed on the first
  key of a section or together with `leading_comment`.
- `oracle` — the oracle projection: `class`, `description`, and optional
  `metadata` (key order preserved on emission). Shared HuggingFace entries
  must satisfy `metadata.hf_dataset_name == source.dataset` and, when the
  oracle carries them, `metadata.hf_split == source.split` and
  `metadata.hf_subset == source.subset`; the generator fails closed on a
  mismatch. `metadata` is omitted entirely for oracle entries that carry none
  (`sharegpt`, `spec_bench`).
- `native: false` — oracle-only entry (`weka_hf`): never emitted into the
  native catalog, and must not carry native fields.

## Pin-bump procedure

When Python AIPerf's registry changes upstream (for example a new public
dataset lands in ai-dynamo/aiperf):

1. Fetch Python AIPerf at the new revision and re-extract the snapshot:
   `python3 tools/public_dataset_catalogs.py --extract-snapshot <path-to-plugins.yaml> --pin <new-sha>`.
   Audit upstream loader semantics: loader-body changes can invalidate divergence evidence even when registry
   metadata is unchanged.
2. `make check-public-dataset-catalogs` now fails, naming every key whose
   oracle projection drifted or is missing from the manifest.
3. Port the changes into `catalog.yaml` (new/changed `oracle:` blocks,
   `oracle.order`, banners; new shared keys also need native fields and a
   section), update `oracle.pin`, and `make generate-public-dataset-catalogs`.
4. Commit the manifest, the regenerated native catalog, and the snapshot
   together.
