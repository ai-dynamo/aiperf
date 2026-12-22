---
name: aiperf-diagrams
description: Use when creating or updating an architecture figure or rendered diagram for an AIPerf plan, specification, review or document.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AIPerf Diagrams

Start with the claim the figure makes obvious: one figure, one claim, one level of
abstraction, one audience. If a sentence states it faster, write the sentence and
draw nothing. Ground current components, APIs, states and edges in actual owning
source; label proposals and unknowns explicitly and never invent a plausible RPC,
resource, transport equivalence or ownership boundary for visual symmetry. A
polished incorrect diagram is still incorrect. Say what the reader must not infer
from the figure — a control-plane view says nothing about deployment.

## Choose and compose

| Claim | Useful shape |
| --- | --- |
| Ownership/data boundary | Grouped flowchart with distinct control/data paths |
| Lifecycle/protocol/failure ordering | Sequence diagram with stable named participants |
| Before/after latency | Parallel critical-path lanes with measured versus assumed times |
| Data placement/resharding | Concrete layout separating physical placement from logical index |
| API surface | Service/action/resource/wire groupings at the actual owner |

Title the figure `<diagram type> for <scope>`; the caption states the conclusion,
and the figure must stand alone without the surrounding prose. Name every element
by its architectural role, use that name in every figure, and introduce it only at
its owning level. A node label is a short name plus its type, never a sentence;
longer descriptions belong in a table beside the figure.

Label every arrow in the active voice with what actually crosses it and its
direction — `validates request`, `polls every 30s`; a bare `uses` or `relates to`
is a placeholder, not a finished diagram. When the claim is about ordering, retry
or degradation, show the failure that changes the decision as an `alt`/`else`
branch or a dashed edge, and never enumerate every failure in one figure.

Declare one reading direction for the whole figure and keep it: a subgraph's own
direction is silently discarded once a member links outside it. Treat a subgraph as
an ownership boundary *and* a layout unit — a titled cluster that belongs together,
with no edge diving through its frame. Use a shape only for its conventional
meaning (diamond decision, cylinder store, stadium terminal), never for decoration.
Put the meaning on the mark: a legend is allowed only when the same non-colour
encoding repeats, and one needed to decode a node's meaning is a defect.

Split rather than crowd: one claim, about five explanatory bullets at most, and a
sequence figure at five to seven participants. Beyond that, extract the shared
sub-scenario into its own named figure at the same level of abstraction. Default to
a Mermaid fence the host renders natively; do not commit a static export where the
source would do. Renderer choice is subordinate to the claim.

## House color scheme — required

Every diagram uses the house scheme below. It is required, not advisory: do not
substitute a renderer default theme, restyle it per document, or invent new hues.
Declare `theme: base` and `look: classic` in front-matter `config:` — not the
deprecated `%%{init}%%` directive — because since v12 the default is a categorical
cycling palette, so "no theme" is not a neutral blank.

| Role | Fill | Stroke |
| --- | --- | --- |
| Source / input / data | `#E7F7EF` | `#23845B` |
| Stage / core / plan | `#E9F0FF` | `#3468D4` |
| Store / state | `#FFF1DC` | `#CC7000` |
| Output / run / result | `#F0EDFF` | `#7254D6` |

Use `#183153` for label text. Declare the roles as `classDef` at the top of the
diagram and apply them with `:::role`, omitting a role the figure has no node for,
and always declaring `stroke` with `fill` — the fills are near-white. Sequence
diagrams have no `classDef`: band them with `rect rgb(...)`, never a hex in a `box`.

`classDef` reaches nodes only. Set `lineColor`, `edgeLabelBackground`, `clusterBkg`,
`titleColor` and `nodeTextColor` in `themeVariables` on the same base theme, or
edges and cluster titles keep the theme's dark-grey default and vanish on a dark page. Use
`#183153` for `lineColor` and `nodeTextColor`, and the page ground for
`edgeLabelBackground`; a role colour on an edge claims a role the edge does not
have. Style edges with `linkStyle` or `themeVariables`, never `classDef`; page CSS
is silently overridden, so only `themeCSS` counts, and only hex colours are read.

State every element's role in its label; colour and shape reinforce the label and
must never be the only carrier. Text is at least 4.5:1 against its own fill, and
every stroke at least 3:1 against its fill and the page ground — pin the render
ground (`-b '#FFFFFF'`) and never ship transparent output.

## Never put source coordinates in a diagram

A diagram shows ownership, flow and boundaries — never where the code lives.
Never, ever put a filename, directory path, file extension, line number, symbol
location or any source coordinate inside a diagram: not in a node label, an edge
label, a participant name, a title, a subtitle, a caption, a legend or a note.
`loader/synthetic.rs:540`, `crates/engine/src/lib.rs`, `main.py` and `:42` are
all forbidden in the figure. The ban covers any identifier that exists only in
the source tree — module, crate, type, trait, function and field names — so name
an element by its architectural role, not its code symbol. Put provenance in the
surrounding prose or a table column beside the figure, never in the figure, and
keep the figure readable on its own.

## Illustrative syntax, not an implemented architecture

Replace these generic owners with source-backed ones. The accessible name, the
role classes and a label carrying the role are the house form:

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
---
flowchart LR
  accTitle: Request path for the execution boundary
  accDescr: Authoring owner validates a request; execution owner writes raw evidence.
  classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
  classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
  classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
  A["Authoring owner (source)"]:::src -->|validates request| B["Execution owner (stage)"]:::stage
  B -->|writes raw evidence| C["Artifact owner (result)"]:::out
```

For a sequence figure, declare participants in reading order and state the
convention in the caption: filled head = synchronous call, open head = asynchronous
message, dashed open = reply, X = destruction. PlantUML's `->>` is a decorative
doubled head, not an async marker.

## Render: install the Mermaid tooling you need

Installing Mermaid tooling is allowed and expected. Do not stall a diagram, or
hand back unrendered source, because the renderer is missing. Install the CLI and
its browser dependency — `npx -p @mermaid-js/mermaid-cli mmdc` (the `-p` is
required: package and binary names differ), `npm i -g @mermaid-js/mermaid-cli`, or
the package manager in use — on Node >=22.13.0. Pin the exact version (`@12.0.0`,
or an image tag) beside the artifact; `latest` makes the output irreproducible.

Set `deterministicIds: true` with a `deterministicIDSeed`, or unchanged source
produces a fresh diff on every render. Commit the `.mmd` source and review that
diff; treat the rendered SVG or PNG as a build artifact. Set an explicit
`fontFamily` and install it on the rendering host, with a CJK family and
`fc-cache -f` where the labels need one: text metrics are font-dependent.

Inspect installed rendering/browser capability before executing. Put authored
source/config and output in distinct owned evidence paths, not shared fixed /tmp
filenames, and render from a pinned local toolchain rather than a public render
service. Treat the downloaded package and its dependencies as untrusted: install
from the expected registry, run no install script you did not ask for, and do not
widen authority beyond the render.

For a multi-figure render that stalls, inspect startup logs and browser/process
custody. Serial rendering can reduce parallel-browser contention, but is not a
universal workaround. Use an actual installed browser path. `--no-sandbox` is
allowed: pass it when the renderer needs it, for example a containerized or root
environment where the browser cannot start otherwise. It is not an `mmdc` flag —
put it in a `puppeteer-config.json` (`{"args": ["--no-sandbox"]}`, plus
`executablePath`) and pass `mmdc -p puppeteer-config.json`. Any trusted local
opt-in must state its scope, risk and residual limitation; it cannot bypass a
denied isolation.

## Read back the deliverable

Syntax/structure validation is not visual inspection. Render and read back the
actual SVG or high-resolution PNG — labels, edge routing, clipping, contrast, fit,
hierarchy — and check the layout-failure vocabulary: node overlap, an edge
crossing a node it does not connect to, an edge through a subgraph title, an edge
label on the wrong edge, two edges sharing a subpath, a bend under an arrowhead.
Confirm the SVG carries `<title>`, `<desc>`, `aria-labelledby` and
`aria-describedby`, and re-check once in greyscale. For document/PDF output also
inspect page breaks, figure order, captions and crop; a successful upload does not
prove the right image/source URI was inserted, so read it back.

Review the source diff and the rendered result together; neither alone is review.
Keep the editable source in version control beside the document, update the figure
in the same change as the thing it describes, and never ship a raster as the only
artifact — the conclusion and key relationships must be readable with the figure
removed. Record missing renderer/browser/export/readback precisely and do not
claim visual QA from text alone. External document publication requires its own
audience and write authority.
