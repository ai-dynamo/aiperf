<!--
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Third-Party Asset Attributions

This document provides attribution information for third-party code and assets used in this project.

## Hugging Face Datasets JSON preparation

The Rust schema, path and batch preparation in `crates/workloads/src/agentx/hf_dataset/`
adapts the JSON builder and helpers from Hugging Face Datasets 5.1.0:
`datasets/packaged_modules/json/json.py` and `datasets/utils/json.py`.
The implementation is modified for native typed decoding and lexical number
preservation. Datasets is licensed under Apache-2.0, whose terms are included
in this distribution's `LICENSE`.

Source: <https://github.com/huggingface/datasets/tree/5.1.0/src/datasets>

## RapidJSON numeric admission

The positive-exponent admission algorithm in
`crates/workloads/src/agentx/hf_dataset/arrow.rs` adapts RapidJSON's `ParseNumber` in
`include/rapidjson/reader.h`, commit
`232389d4f1012dddec4ef84861face2d2ba85709`, as pinned by Arrow 26.0.0.
Only the numeric-admission algorithm is adapted, not the JSON-checker component.

```text
Copyright (C) 2015 THL A29 Limited, a Tencent company, and Milo Yip. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Pandas UltraJSON numeric algorithms

The numeric algorithms in `crates/workloads/src/agentx/hf_numeric.rs` are adapted from
pandas 2.3.3, commit `9c8bc3e55188c8aff37207a74f1dd144980b8874`,
`pandas/_libs/src/vendored/ujson/lib/ultrajsondec.c` and `ultrajsonenc.c`.
The original source notices and `LICENSES/ULTRAJSON_LICENSE` follow.

```text
Copyright (c) 2011-2013, ESN Social Software AB and Jonas Tarnstrom
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
* Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.
* Neither the name of the ESN Social Software AB nor the
names of its contributors may be used to endorse or promote products
derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL ESN SOCIAL SOFTWARE AB OR JONAS TARNSTROM BE
LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Portions of code from MODP_ASCII - Ascii transformations (upper/lower, etc)
https://github.com/client9/stringencoders
Copyright (c) 2007  Nick Galbreath -- nickg [at] modp [dot] com. All rights
reserved.

Numeric decoder derived from TCL library
https://www.opensource.apple.com/source/tcl/tcl-14/tcl/license.terms
* Copyright (c) 1988-1993 The Regents of the University of California.
* Copyright (c) 1994 Sun Microsystems, Inc.

----

Developed by ESN, an Electronic Arts Inc. studio.
Copyright (c) 2014, Electronic Arts Inc.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
* Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.
* Neither the name of ESN, Electronic Arts Inc. nor the
names of its contributors may be used to endorse or promote products
derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL ELECTRONIC ARTS INC. BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

----

Portions of code from MODP_ASCII - Ascii transformations (upper/lower, etc)
https://github.com/client9/stringencoders

  Copyright 2005, 2006, 2007
  Nick Galbreath -- nickg [at] modp [dot] com
  All rights reserved.

  Redistribution and use in source and binary forms, with or without
  modification, are permitted provided that the following conditions are
  met:

    Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.

    Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in the
    documentation and/or other materials provided with the distribution.

    Neither the name of the modp.com nor the names of its
    contributors may be used to endorse or promote products derived from
    this software without specific prior written permission.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
  A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
  OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
  SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
  LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
  DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
  THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
  (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

  This is the standard "new" BSD license:
  http://www.opensource.org/licenses/bsd-license.php

https://github.com/client9/stringencoders/blob/cfd5c1507325ae497ea9bacdacba12c0ffd79d30/COPYING

----

Numeric decoder derived from from TCL library
https://opensource.apple.com/source/tcl/tcl-14/tcl/license.terms
 * Copyright (c) 1988-1993 The Regents of the University of California.
 * Copyright (c) 1994 Sun Microsystems, Inc.

  This software is copyrighted by the Regents of the University of
  California, Sun Microsystems, Inc., Scriptics Corporation, ActiveState
  Corporation and other parties.  The following terms apply to all files
  associated with the software unless explicitly disclaimed in
  individual files.

  The authors hereby grant permission to use, copy, modify, distribute,
  and license this software and its documentation for any purpose, provided
  that existing copyright notices are retained in all copies and that this
  notice is included verbatim in any distributions. No written agreement,
  license, or royalty fee is required for any of the authorized uses.
  Modifications to this software may be copyrighted by their authors
  and need not follow the licensing terms described here, provided that
  the new terms are clearly indicated on the first page of each file where
  they apply.

  IN NO EVENT SHALL THE AUTHORS OR DISTRIBUTORS BE LIABLE TO ANY PARTY
  FOR DIRECT, INDIRECT, SPECIAL, INCIDENTAL, OR CONSEQUENTIAL DAMAGES
  ARISING OUT OF THE USE OF THIS SOFTWARE, ITS DOCUMENTATION, OR ANY
  DERIVATIVES THEREOF, EVEN IF THE AUTHORS HAVE BEEN ADVISED OF THE
  POSSIBILITY OF SUCH DAMAGE.

  THE AUTHORS AND DISTRIBUTORS SPECIFICALLY DISCLAIM ANY WARRANTIES,
  INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE, AND NON-INFRINGEMENT.  THIS SOFTWARE
  IS PROVIDED ON AN "AS IS" BASIS, AND THE AUTHORS AND DISTRIBUTORS HAVE
  NO OBLIGATION TO PROVIDE MAINTENANCE, SUPPORT, UPDATES, ENHANCEMENTS, OR
  MODIFICATIONS.

  GOVERNMENT USE: If you are acquiring this software on behalf of the
  U.S. government, the Government shall have only "Restricted Rights"
  in the software and related documentation as defined in the Federal
  Acquisition Regulations (FARs) in Clause 52.227.19 (c) (2).  If you
  are acquiring the software on behalf of the Department of Defense, the
  software shall be classified as "Commercial Computer Software" and the
  Government shall have only "Restricted Rights" as defined in Clause
  252.227-7013 (c) (1) of DFARs.  Notwithstanding the foregoing, the
  authors grant the U.S. Government and others acting in its behalf
  permission to use and distribute the software in accordance with the
  terms specified in this license.
```

## Text Assets

### Shakespeare Complete Works

**Asset Information:**
- **File(s)**: [`crates/workloads/assets/dataset_synthesis/shakespeare.txt`](crates/workloads/assets/dataset_synthesis/shakespeare.txt)
- **Author**: William Shakespeare (1564-1616)
- **License**: Public Domain
- **Status**: Works created before copyright law; no restrictions apply

**License Text:**

> These works by William Shakespeare are in the public domain worldwide. No permission is required for any use.

## Image Assets

### Getty Museum Images

**Asset Information:**
- **Files**:
  - [`crates/workloads/assets/dataset_synthesis/source_images/0bfd8fdf-457f-43c8-9253-a2346d37d26a_1024.jpg`](crates/workloads/assets/dataset_synthesis/source_images/0bfd8fdf-457f-43c8-9253-a2346d37d26a_1024.jpg) - [Object 103QTD](https://www.getty.edu/art/collection/object/103QTD)
  - [`crates/workloads/assets/dataset_synthesis/source_images/119544eb-9bbf-47d1-8d93-a51de6370295_861.jpg`](crates/workloads/assets/dataset_synthesis/source_images/119544eb-9bbf-47d1-8d93-a51de6370295_861.jpg) - [Object 103SNG](https://www.getty.edu/art/collection/object/103SNG)
  - [`crates/workloads/assets/dataset_synthesis/source_images/1ba066e0-7291-4ef4-8a6e-e8724af7f046_865.jpg`](crates/workloads/assets/dataset_synthesis/source_images/1ba066e0-7291-4ef4-8a6e-e8724af7f046_865.jpg) - [Object 10962M](https://www.getty.edu/art/collection/object/10962M)
  - [`crates/workloads/assets/dataset_synthesis/source_images/c946f826-4a9a-4ca2-b891-9f791d38092b_1024.jpg`](crates/workloads/assets/dataset_synthesis/source_images/c946f826-4a9a-4ca2-b891-9f791d38092b_1024.jpg) - [Object 103RQ6](https://www.getty.edu/art/collection/object/103RQ6)
- **License**: CC0 1.0 Universal (Public Domain Dedication)
- **Attribution** (recommended): Digital image courtesy of Getty's Open Content Program

**License Text:**

> Creative Commons Legal Code
>
> CC0 1.0 Universal
>
>     CREATIVE COMMONS CORPORATION IS NOT A LAW FIRM AND DOES NOT PROVIDE
>     LEGAL SERVICES. DISTRIBUTION OF THIS DOCUMENT DOES NOT CREATE AN
>     ATTORNEY-CLIENT RELATIONSHIP. CREATIVE COMMONS PROVIDES THIS
>     INFORMATION ON AN "AS-IS" BASIS. CREATIVE COMMONS MAKES NO WARRANTIES
>     REGARDING THE USE OF THIS DOCUMENT OR THE INFORMATION OR WORKS
>     PROVIDED HEREUNDER, AND DISCLAIMS LIABILITY FOR DAMAGES RESULTING FROM
>     THE USE OF THIS DOCUMENT OR THE INFORMATION OR WORKS PROVIDED
>     HEREUNDER.
>
> Statement of Purpose
>
> The laws of most jurisdictions throughout the world automatically confer
> exclusive Copyright and Related Rights (defined below) upon the creator
> and subsequent owner(s) (each and all, an "owner") of an original work of
> authorship and/or a database (each, a "Work").
>
> Certain owners wish to permanently relinquish those rights to a Work for
> the purpose of contributing to a commons of creative, cultural and
> scientific works ("Commons") that the public can reliably and without fear
> of later claims of infringement build upon, modify, incorporate in other
> works, reuse and redistribute as freely as possible in any form whatsoever
> and for any purposes, including without limitation commercial purposes.
> These owners may contribute to the Commons to promote the ideal of a free
> culture and the further production of creative, cultural and scientific
> works, or to gain reputation or greater distribution for their Work in
> part through the use and efforts of others.
>
> For these and/or other purposes and motivations, and without any
> expectation of additional consideration or compensation, the person
> associating CC0 with a Work (the "Affirmer"), to the extent that he or she
> is an owner of Copyright and Related Rights in the Work, voluntarily
> elects to apply CC0 to the Work and publicly distribute the Work under its
> terms, with knowledge of his or her Copyright and Related Rights in the
> Work and the meaning and intended legal effect of CC0 on those rights.
>
> 1. Copyright and Related Rights. A Work made available under CC0 may be
> protected by copyright and related or neighboring rights ("Copyright and
> Related Rights"). Copyright and Related Rights include, but are not
> limited to, the following:
>
>   i. the right to reproduce, adapt, distribute, perform, display,
>      communicate, and translate a Work;
>  ii. moral rights retained by the original author(s) and/or performer(s);
> iii. publicity and privacy rights pertaining to a person's image or
>      likeness depicted in a Work;
>  iv. rights protecting against unfair competition in regards to a Work,
>      subject to the limitations in paragraph 4(a), below;
>   v. rights protecting the extraction, dissemination, use and reuse of data
>      in a Work;
>  vi. database rights (such as those arising under Directive 96/9/EC of the
>      European Parliament and of the Council of 11 March 1996 on the legal
>      protection of databases, and under any national implementation
>      thereof, including any amended or successor version of such
>      directive); and
> vii. other similar, equivalent or corresponding rights throughout the
>      world based on applicable law or treaty, and any national
>      implementations thereof.
>
> 2. Waiver. To the greatest extent permitted by, but not in contravention
> of, applicable law, Affirmer hereby overtly, fully, permanently,
> irrevocably and unconditionally waives, abandons, and surrenders all of
> Affirmer's Copyright and Related Rights and associated claims and causes
> of action, whether now known or unknown (including existing as well as
> future claims and causes of action), in the Work (i) in all territories
> worldwide, (ii) for the maximum duration provided by applicable law or
> treaty (including future time extensions), (iii) in any current or future
> medium and for any number of copies, and (iv) for any purpose whatsoever,
> including without limitation commercial, advertising or promotional
> purposes (the "Waiver"). Affirmer makes the Waiver for the benefit of each
> member of the public at large and to the detriment of Affirmer's heirs and
> successors, fully intending that such Waiver shall not be subject to
> revocation, rescission, cancellation, termination, or any other legal or
> equitable action to disrupt the quiet enjoyment of the Work by the public
> as contemplated by Affirmer's express Statement of Purpose.
>
> 3. Public License Fallback. Should any part of the Waiver for any reason
> be judged legally invalid or ineffective under applicable law, then the
> Waiver shall be preserved to the maximum extent permitted taking into
> account Affirmer's express Statement of Purpose. In addition, to the
> extent the Waiver is so judged Affirmer hereby grants to each affected
> person a royalty-free, non transferable, non sublicensable, non exclusive,
> irrevocable and unconditional license to exercise Affirmer's Copyright and
> Related Rights in the Work (i) in all territories worldwide, (ii) for the
> maximum duration provided by applicable law or treaty (including future
> time extensions), (iii) in any current or future medium and for any number
> of copies, and (iv) for any purpose whatsoever, including without
> limitation commercial, advertising or promotional purposes (the
> "License"). The License shall be deemed effective as of the date CC0 was
> applied by Affirmer to the Work. Should any part of the License for any
> reason be judged legally invalid or ineffective under applicable law, such
> partial invalidity or ineffectiveness shall not invalidate the remainder
> of the License, and in such case Affirmer hereby affirms that he or she
> will not (i) exercise any of his or her remaining Copyright and Related
> Rights in the Work or (ii) assert any associated claims and causes of
> action with respect to the Work, in either case contrary to Affirmer's
> express Statement of Purpose.
>
> 4. Limitations and Disclaimers.
>
>  a. No trademark or patent rights held by Affirmer are waived, abandoned,
>     surrendered, licensed or otherwise affected by this document.
>  b. Affirmer offers the Work as-is and makes no representations or
>     warranties of any kind concerning the Work, express, implied,
>     statutory or otherwise, including without limitation warranties of
>     title, merchantability, fitness for a particular purpose, non
>     infringement, or the absence of latent or other defects, accuracy, or
>     the present or absence of errors, whether or not discoverable, all to
>     the greatest extent permissible under applicable law.
>  c. Affirmer disclaims responsibility for clearing rights of other persons
>     that may apply to the Work or any use thereof, including without
>     limitation any person's Copyright and Related Rights in the Work.
>     Further, Affirmer disclaims responsibility for obtaining any necessary
>     consents, permissions or other rights required for any use of the
>     Work.
>  d. Affirmer understands and acknowledges that Creative Commons is not a
>     party to this document and has no duty or obligation with respect to
>     this CC0 or use of the Work.

## Benchmark Assets

### Harbor registry snapshot metadata

**Asset Information:**
- **Files**: [`crates/aiperf/tests/fixtures/swebench-verified-v1.lock.json`](crates/aiperf/tests/fixtures/swebench-verified-v1.lock.json), [`crates/eval/src/runs/trial/data/swebench-verified-known-issues.json`](crates/eval/src/runs/trial/data/swebench-verified-known-issues.json)
- **Source**: [Harbor revision `bf991e490394ef9c3250a6db2bc5cbda903cb4c3`](https://github.com/harbor-framework/harbor/tree/bf991e490394ef9c3250a6db2bc5cbda903cb4c3), `registry.json` and `adapters/swebench/README.md` known-issues annotations
- **Author**: Harbor contributors
- **License**: Apache License 2.0, as recorded by Harbor's `LICENSE` at that revision
- **Usage**: Pinned dataset identifiers, source URLs/commits/paths and known-issues metadata. AIPerf adds calculated source/package digests; the executable lock is generated by the native importer. This is a checked-in registry snapshot, not live Harbor Hub membership.
- **Fixture identity**: Canonical V1 executable lock SHA-256 `a34f12a992f32b6423ec342baf26741757f152231afe9c366f9039e59097306a`; file-byte SHA-256 `fa0e49aed670e3e272d5168b12b552b460b69b9e84febba97a833f5c318162c9`; source registry blob SHA-256 `da1446bce05eabbd72a25eb9eef5a2f5db94645ce88c28e2497581433b3d2e60`. The registry URL spelling `https://github.com/harbor-framework/harbor.git` is part of that identity.
- **Content boundary**: No task trees or images are vendored by the fixture. The separately referenced `harbor-datasets` corpus at `86723674f04e4209ac479d0fb75d9d9f44b4377e` has no repository LICENSE; Harbor's license is not asserted as a redistribution license for that corpus or its task content.

**License Text:** The Apache License 2.0 text is provided in this repository's [`LICENSE`](LICENSE); the upstream notice is [Harbor's pinned `LICENSE`](https://github.com/harbor-framework/harbor/blob/bf991e490394ef9c3250a6db2bc5cbda903cb4c3/LICENSE).

### PinchBench

**Asset Information:**
- **Files**: [`crates/workloads/tests/input/fixtures/recorded_agent_replay/benchmark/pinchbench/`](crates/workloads/tests/input/fixtures/recorded_agent_replay/benchmark/pinchbench/)
- **Project**: [pinchbench/skill](https://github.com/pinchbench/skill)
- **Source revision**: `819384ae830492365b8363fc26bc2602e73f216d`
- **Local material**: PinchBench task assets and PinchBench-derived recordings
- **License**: MIT
- **Adaptations**: Documented in the fixture's [`ATTRIBUTION.md`](crates/workloads/tests/input/fixtures/recorded_agent_replay/benchmark/pinchbench/ATTRIBUTION.md)

**License Text:**

> MIT License
>
> Copyright (c) 2026 PinchBench
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## Code Assets

### NumPy `numpy.random`

**Asset Information:**
- **File(s)**:
  - [`crates/core/src/rng/compat/numpy_pcg64.rs`](crates/core/src/rng/compat/numpy_pcg64.rs) — Rust re-implementation of `SeedSequence` + PCG64 bit generation
  - [`crates/core/src/rng/compat/numpy_generator.rs`](crates/core/src/rng/compat/numpy_generator.rs) — Rust re-implementation of `Generator` methods (`random`, `standard_normal`, `integers`, `bytes`, `choice`)
  - [`crates/core/src/rng/compat/numpy_random_state.rs`](crates/core/src/rng/compat/numpy_random_state.rs) — Rust re-implementation of the legacy `RandomState` MT19937 (`init_genrand`, `genrand_int32`, `_rand_int64` bounded sampling)
  - [`crates/core/src/rng/compat/ziggurat_constants.rs`](crates/core/src/rng/compat/ziggurat_constants.rs) — the `ki`/`wi`/`fi` double-precision ziggurat tables, extracted verbatim
- **Source**: [numpy/numpy](https://github.com/numpy/numpy), `numpy/random/{bit_generator.pyx,_generator.pyx,src/distributions/ziggurat_constants.h}` (verified against the 1.26.4 sdist; stream-stable through 2.5.1), plus `numpy/random/{mtrand.pyx,_bounded_integers.pyx.in,src/mt19937/mt19937.c}` for the legacy `RandomState` port (its draw vectors captured from numpy 2.5.4)
- **Author**: NumPy Developers; the `numpy.random` bit generators additionally © Kevin Sheppard
- **License**: BSD-3-Clause (NumPy) / dual NCSA–BSD-3-Clause (`numpy.random`)
- **Usage**: Byte-exact algorithm ports (not literal source copies, except the ziggurat constant tables) used to reproduce `np.random.default_rng(seed)` and legacy `np.random.RandomState(seed)` draw sequences bit-for-bit from Rust, for parity with AIPerf's Python dataset/sampling code paths.

**License Text (NumPy, BSD-3-Clause):**

> Copyright (c) 2005-2023, NumPy Developers.
> All rights reserved.
>
> Redistribution and use in source and binary forms, with or without
> modification, are permitted provided that the following conditions are met:
>
> - Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
> - Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
> - Neither the name of the NumPy Developers nor the names of any contributors may be used to endorse or promote products derived from this software without specific prior written permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
> ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
> WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
> DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
> ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
> (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
> LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
> ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
> (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
> SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

**License Text (`numpy.random`, NCSA):**

> Copyright (c) 2019 Kevin Sheppard. All rights reserved.
>
> Developed by: Kevin Sheppard (kevin.sheppard@economics.ox.ac.uk, kevin.k.sheppard@gmail.com), http://www.kevinsheppard.com
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of
> this software and associated documentation files (the "Software"), to deal with
> the Software without restriction, including without limitation the rights to
> use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
> of the Software, and to permit persons to whom the Software is furnished to do
> so, subject to the following conditions:
>
> Redistributions of source code must retain the above copyright notice, this
> list of conditions and the following disclaimers.
>
> Redistributions in binary form must reproduce the above copyright notice, this
> list of conditions and the following disclaimers in the documentation and/or
> other materials provided with the distribution.
>
> Neither the names of Kevin Sheppard, nor the names of any contributors may be
> used to endorse or promote products derived from this Software without specific
> prior written permission.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
> THE SOFTWARE.

### CPython `random` module

**Asset Information:**
- **File(s)**:
  - [`crates/core/src/rng/compat/python_mt.rs`](crates/core/src/rng/compat/python_mt.rs) — Rust re-implementation of the MT19937 core (`Modules/_randommodule.c`) and `gauss`/`expovariate`/`gammavariate` (`Lib/random.py`)
  - [`crates/core/src/rng/compat/python_random.rs`](crates/core/src/rng/compat/python_random.rs) — Rust re-implementation of `random.Random`'s scalar draw methods (`choice`, `sample`, `randrange`, `randint`, `uniform`, `choices`)
  - [`crates/core/src/cpython_compat/unicode_nonprintable.rs`](crates/core/src/cpython_compat/unicode_nonprintable.rs) — codepoint ranges for the complement of `str.isprintable()`, vendored from CPython 3.13.12's `unicodedata` tables (Unicode 15.1.0; Unicode Character Database data as shipped in CPython, distributed under the Unicode License, https://www.unicode.org/license.txt)
- **Source**: [python/cpython](https://github.com/python/cpython), `Lib/random.py` and `Modules/_randommodule.c` (verified against CPython 3.12.10; MT19937 stream-stable across the 3.x series)
- **Author**: Python Software Foundation
- **License**: PSF License Version 2; the MT19937 core additionally carries the Matsumoto–Nishimura BSD-3-Clause-style notice below
- **Usage**: Byte-exact algorithm ports used to reproduce `random.Random(seed)` draw sequences bit-for-bit from Rust, for parity with AIPerf's Python dataset/sampling code paths.

**License Text (PSF License Version 2):**

> PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2
>
> 1. This LICENSE AGREEMENT is between the Python Software Foundation ("PSF"), and
> the Individual or Organization ("Licensee") accessing and otherwise using this
> software ("Python") in source or binary form and its associated documentation.
>
> 2. Subject to the terms and conditions of this License Agreement, PSF hereby
> grants Licensee a nonexclusive, royalty-free, world-wide license to reproduce,
> analyze, test, perform and/or display publicly, prepare derivative works,
> distribute, and otherwise use Python alone or in any derivative version,
> provided, however, that PSF's License Agreement and PSF's notice of copyright,
> i.e., "Copyright (c) 2001-2026 Python Software Foundation; All Rights Reserved"
> are retained in Python alone or in any derivative version prepared by Licensee.
>
> 3. In the event Licensee prepares a derivative work that is based on or
> incorporates Python or any part thereof, and wants to make the derivative work
> available to others as provided herein, then Licensee hereby agrees to include
> in any such work a brief summary of the changes made to Python.
>
> 4. PSF is making Python available to Licensee on an "AS IS" basis. PSF MAKES NO
> REPRESENTATIONS OR WARRANTIES, EXPRESS OR IMPLIED. BY WAY OF EXAMPLE, BUT NOT
> LIMITATION, PSF MAKES NO AND DISCLAIMS ANY REPRESENTATION OR WARRANTY OF
> MERCHANTABILITY OR FITNESS FOR ANY PARTICULAR PURPOSE OR THAT THE USE OF PYTHON
> WILL NOT INFRINGE ANY THIRD PARTY RIGHTS.
>
> 5. PSF SHALL NOT BE LIABLE TO LICENSEE OR ANY OTHER USERS OF PYTHON FOR ANY
> INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES OR LOSS AS A RESULT OF MODIFYING,
> DISTRIBUTING, OR OTHERWISE USING PYTHON, OR ANY DERIVATIVE THEREOF, EVEN IF
> ADVISED OF THE POSSIBILITY THEREOF.
>
> 6. This License Agreement will automatically terminate upon a material breach of
> its terms and conditions.
>
> 7. Nothing in this License Agreement shall be deemed to create any relationship
> of agency, partnership, or joint venture between PSF and Licensee. This License
> Agreement does not grant permission to use PSF trademarks or trade name in a
> trademark sense to endorse or promote products or services of Licensee, or any
> third party.
>
> 8. By copying, installing or otherwise using Python, Licensee agrees to be bound
> by the terms and conditions of this License Agreement.

**Upstream MT19937 notice** (verbatim from CPython v3.12.10 `Modules/_randommodule.c`, lines 23-59; applies to the MT19937 core in `python_mt.rs`):

```text
   The following are the verbatim comments from the original code:

   A C-program for MT19937, with initialization improved 2002/1/26.
   Coded by Takuji Nishimura and Makoto Matsumoto.

   Before using, initialize the state by using init_genrand(seed)
   or init_by_array(init_key, key_length).

   Copyright (C) 1997 - 2002, Makoto Matsumoto and Takuji Nishimura,
   All rights reserved.

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

     1. Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.

     2. Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in the
    documentation and/or other materials provided with the distribution.

     3. The names of its contributors may not be used to endorse or promote
    products derived from this software without specific prior written
    permission.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### CPython `textwrap` module

**Asset Information:**
- **File(s)**: [`crates/aiperf/src/summary/textwrap.rs`](crates/aiperf/src/summary/textwrap.rs) — Rust port of `textwrap.fill` with the default `TextWrapper` options (`wordsep_re`, `_split`, `_handle_long_word`, `_wrap_chunks`)
- **Source**: [python/cpython](https://github.com/python/cpython), `Lib/textwrap.py` (CPython 3.12 series)
- **Author**: Python Software Foundation (module originally by Greg Ward)
- **License**: PSF License Version 2
- **Usage**: Reproduces `textwrap.fill` output byte-for-byte for the summary renderer's parity with the Python implementation.

**License Text:** identical to the PSF License Version 2 text in the "CPython `random` module" entry above.

### Plotly `plotly_white` template

**Asset Information:**
- **File(s)**: [`crates/workloads/src/authoring_tools/synthesize/plotly_white_template.json`](crates/workloads/src/authoring_tools/synthesize/plotly_white_template.json) — the `plotly_white` figure template as Plotly's Python library inlines it under `layout.template` (vendored verbatim; consumed by `plot_report.rs`)
- **Source**: [plotly/plotly.py](https://github.com/plotly/plotly.py) (`plotly.io.templates["plotly_white"]`), rendered for the Plotly.js 2.35.2 bundle that `plot_report.rs` references; the exact plotly.py release the template was captured from is not recorded
- **Author**: Plotly Technologies Inc.
- **License**: MIT License
- **Usage**: Reproduces the Plotly figure byte stream of the Python plot report.

**License Text:**

> MIT License
>
> Copyright (c) 2016-2026 Plotly Technologies Inc.
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

### latex2sympy2-extended `normalize_latex`

**Asset Information:**
- **File(s)**: [`crates/results/src/accuracy/graders/grader/latex_norm.rs`](crates/results/src/accuracy/graders/grader/latex_norm.rs) — line-by-line Rust port of `latex2sympy2_extended.math_normalization.normalize_latex`, including its unit table and regular expressions
- **Source**: [huggingface/latex2sympy2_extended](https://github.com/huggingface/latex2sympy2_extended) (PyPI: `latex2sympy2-extended`, version 1.0.6), a fork of [OrangeX4/latex2sympy2](https://github.com/OrangeX4/latex2sympy2)
- **Author**: latex2sympy contributors (the upstream license names "latex2sympy"); extended by Hugging Face
- **License**: MIT License
- **Usage**: Reproduces the oracle's LaTeX normalization so extracted answers compare identically.

**License Text:**

> The MIT License (MIT)
>
> Copyright 2016, latex2sympy
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

### Weights & Biases `wandb_internal.proto`

**Asset Information:**
- **File(s)**: [`crates/results/src/export/wandb/proto.rs`](crates/results/src/export/wandb/proto.rs) — minimal `prost` subset of the message shapes and field numbers
- **Source**: [wandb/wandb](https://github.com/wandb/wandb), `wandb_internal.proto` (wandb 0.28.0)
- **Author**: Weights and Biases, Inc.
- **License**: MIT License
- **Usage**: Wire-compatible encoding for the offline W&B table upload.

**License Text:**

> MIT License
>
> Copyright (c) 2021 Weights and Biases, Inc.
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

### Rich (terminal rendering)

**Asset Information:**
- **File(s)**: [`crates/results/src/rich.rs`](crates/results/src/rich.rs) and the [`crates/results/src/rich/`](crates/results/src/rich/) module — Rust port of the subset of Rich that AIPerf's console output uses (cells, color, style, markup, text, wrapping, table, panel, rule, console rendering). Vendored Rich data: the cell-width table in [`rich/cells.rs`](crates/results/src/rich/cells.rs) and the generated tables [`rich/generated/color_names.rs`](crates/results/src/rich/generated/color_names.rs), [`default_styles.rs`](crates/results/src/rich/generated/default_styles.rs), [`emoji_codes.rs`](crates/results/src/rich/generated/emoji_codes.rs) and [`palettes.rs`](crates/results/src/rich/generated/palettes.rs)
- **Source**: [Textualize/rich](https://github.com/Textualize/rich) (PyPI: `rich`, version 14.1.0)
- **Author**: Will McGugan
- **License**: MIT License
- **Usage**: Reproduces Rich's console and table output byte-for-byte for parity with the Python implementation.

**License Text:**

> Copyright (c) 2020 Will McGugan
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

### DeepEval BIG-Bench Hard prompts (derived from BIG-Bench-Hard)

**Asset Information:**
- **File(s)**: [`crates/workloads/assets/accuracy/bbh/cot_prompts/`](crates/workloads/assets/accuracy/bbh/cot_prompts/) and [`crates/workloads/assets/accuracy/bbh/shot_prompts/`](crates/workloads/assets/accuracy/bbh/shot_prompts/) (27 subtask files each), embedded by [`crates/workloads/src/accuracy/benchmarks/bbh_assets.rs`](crates/workloads/src/accuracy/benchmarks/bbh_assets.rs)
- **Source**: [confident-ai/deepeval](https://github.com/confident-ai/deepeval), `deepeval/benchmarks/big_bench_hard/{cot,shot}_prompts/*.txt`. All 54 files are byte-identical to the upstream `main` branch as checked on 2026-12-18; the DeepEval release they were first copied from is not recorded in this repository.
- **Author**: Confident AI Inc.
- **License**: Apache License 2.0 ("Copyright [2024] [Confident AI Inc.]"); license text identical to the Apache License 2.0 text in the HTM entry above.
- **Underlying prompts**: DeepEval's prompt files are adapted from the BIG-Bench Hard chain-of-thought prompts ([suzgunmirac/BIG-Bench-Hard](https://github.com/suzgunmirac/BIG-Bench-Hard), `cot-prompts/`, MIT License, Copyright (c) 2022 suzgunmirac). The DeepEval copies differ from that repository's files (for example the training-corpus canary header is absent and some wording is edited), so they are not verbatim BIG-Bench-Hard files; the BIG-Bench-Hard notice is retained here as the origin of the prompt content.
- **Usage**: Canonical per-subtask few-shot and chain-of-thought prompts for the native BBH accuracy benchmark, so prompts are byte-equal to DeepEval's without a Python or network dependency.

**BIG-Bench-Hard License Text:**

> MIT License
>
> Copyright (c) 2022 suzgunmirac
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

### SPEED-Bench prompt builder (NVIDIA NeMo Gym)

**Asset Information:**
- **File(s)**: [`crates/workloads/src/dataset/public_formats/speed_bench/prepare.rs`](crates/workloads/src/dataset/public_formats/speed_bench/prepare.rs) — Rust port of the `_fetch_all_turns_data` prompt builder and its generators, including the prompt templates it reproduces byte-for-byte; consumed by the sibling `speed_bench` resolver modules
- **Source**: [NVIDIA-NeMo/Gym](https://github.com/NVIDIA-NeMo/Gym), `benchmarks/speed-bench/prepare.py` (the SPEED-Bench v1.1 preparation contract named in `docs/tutorials/speed-bench.md`). The same `_fetch_all_turns_data` function also appears in [NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer) at `examples/specdec_bench/specdec_bench/datasets/speed.py`. The upstream commit this port was made from is not recorded in this repository.
- **Author**: NVIDIA CORPORATION & AFFILIATES
- **License**: Apache License 2.0 (SPDX `Apache-2.0`; both upstream files carry NVIDIA SPDX headers and the standard Apache-2.0 notice). Because the port is NVIDIA-authored and the project is Apache-2.0, no third-party text beyond this attribution is required.
- **Data**: The `nvidia/SPEED-Bench` dataset (pinned to revision `fa4e669bee2a4393c56aa8ed05a7c667897f9590`) is not redistributed with AIPerf; it is fetched at run time under the NVIDIA Evaluation Dataset License Agreement (HuggingFace license tag `other`), and its placeholder rows are rebuilt from source datasets under those datasets' own terms.
- **Usage**: Reconstructs SPEED-Bench prompts exactly as upstream assembled them, so reconstructed rows validate against the pinned manifests.

### Kopf (Kubernetes operator framework)

**Asset Information:**
- **File(s)**: [`crates/kube/src/operator/engine/json_paths.rs`](crates/kube/src/operator/engine/json_paths.rs) — port of the `kopf._cogs.structs.dicts` helpers (`parse_field`, `resolve`, `cherrypick`, `remove`, `ensure`); [`crates/kube/src/operator/http/admission.rs`](crates/kube/src/operator/http/admission.rs) — port of the webhook functions `WebhookServer._serve`, `serve_admission_request` and `build_response`. The reconcile engine under `crates/kube/src/operator/engine/` also reimplements Kopf's observable behavior (handler matching, finalizers, progress annotations, retry and error back-off tables, for example `error_backoffs` in `client.rs`) without copying further Kopf source.
- **Source**: [nolar/kopf](https://github.com/nolar/kopf) (PyPI: `kopf`); the repository cites Kopf 1.44.6 (`crates/kube/src/operator/engine/client.rs`). The release each ported function was taken from is not otherwise recorded.
- **Author**: Sergey Vasilyev and Zalando SE
- **License**: MIT License (the text below is the `LICENSE` file of the 1.44.6 tag)
- **Usage**: Preserves the observable behavior of the retired Python operator, which ran on Kopf.

**License Text:**

> MIT License
>
> Copyright (c) 2020-2025 Sergey Vasilyev <nolar@nolar.info>
> Copyright (c) 2019-2020 Zalando SE
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

### botocore partition table

**Asset Information:**
- **File(s)**: [`crates/core/src/config/aws_regions.rs`](crates/core/src/config/aws_regions.rs) — the `partitions` of botocore's `endpoints.json` (DNS suffixes, region regexes and explicit region lists), pinned statically
- **Source**: [boto/botocore](https://github.com/boto/botocore), `botocore/data/endpoints.json` at version 1.40.61 (the version the Python reference's lockfile resolves)
- **Author**: Amazon.com, Inc. or its affiliates
- **License**: Apache License 2.0. The botocore `NOTICE` reads "Botocore, Copyright 2012-2022 Amazon.com, Inc. or its affiliates. All Rights Reserved."; license text identical to the Apache License 2.0 text in the HTM entry above.
- **Usage**: Resolves an AWS region to its partition DNS suffix exactly as the Python reference does.

## Tokenizer Data

### OpenAI tiktoken Encoding Data

**Asset Information:**
- **File(s)**: `o200k_base.tiktoken` (pre-cached in Docker image at `/opt/tiktoken_cache/`)
- **Source**: [openai/tiktoken](https://github.com/openai/tiktoken) via `https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken`
- **Author**: OpenAI and Shantanu Jain
- **License**: MIT License

**License Text:**

> MIT License
>
> Copyright (c) 2022 OpenAI, Shantanu Jain
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## Code Assets

### Native vLLM gRPC schemas

**Asset Information:**
- **File(s)**: [`crates/core/proto/vllm/control.proto`](crates/core/proto/vllm/control.proto), [`crates/core/proto/vllm/inference.proto`](crates/core/proto/vllm/inference.proto), and their [`crates/core/proto/vllm/upstream.toml`](crates/core/proto/vllm/upstream.toml) integrity manifest
- **Source**: [vLLM revision `e30bf70c5dfb90fd9b31a8f4692b49df9b223704`](https://github.com/vllm-project/vllm/tree/e30bf70c5dfb90fd9b31a8f4692b49df9b223704/rust/proto)
- **Author**: vLLM contributors
- **License**: Apache License 2.0
- **Usage**: Native vLLM `Inference` and `Control` protobuf contracts. The source files are byte-exact upstream copies. The integrity manifest pins SHA-256 digests of both complete files and the complete descriptor generated by the crate's pinned Rust `protox` compiler. Repository policy and `tools/check_vllm_descriptor.py` check source integrity without compilation; the tool can also verify an explicitly supplied generated descriptor. The owning crate's provenance test verifies its build-generated descriptor. No descriptor binary or handwritten vLLM DTO is checked in.

**License Text:** The Apache License 2.0 text is provided in this repository's [`LICENSE`](LICENSE).

### fzstd (Zstandard decompressor)

**Asset Information:**
- **File(s)**: [`src/aiperf/analysis/fzstd.umd.js`](src/aiperf/analysis/fzstd.umd.js) (vendored UMD build, v0.1.1)
- **Source**: [101arrowz/fzstd](https://github.com/101arrowz/fzstd) (npm: `fzstd`)
- **Author**: Arjun Barrett
- **License**: MIT License
- **Usage**: Inlined into the `aiperf analyze turn-messages` HTML viewer to decompress the embedded zstd payload client-side (no network, no WASM).

**License Text:**

> MIT License
>
> Copyright (c) 2020 Arjun Barrett
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

### Preact (browser runtime)

**Asset Information:**
- **File(s)**: [`crates/kube/assets/operator-ui/vendor/preact.mjs`](crates/kube/assets/operator-ui/vendor/preact.mjs), [`crates/kube/assets/operator-ui/vendor/preact-hooks.mjs`](crates/kube/assets/operator-ui/vendor/preact-hooks.mjs), [`crates/aiperf/assets/dashboard/vendor/preact.mjs`](crates/aiperf/assets/dashboard/vendor/preact.mjs), [`crates/aiperf/assets/dashboard/vendor/preact-hooks.mjs`](crates/aiperf/assets/dashboard/vendor/preact-hooks.mjs) (vendored ESM builds, v10.25.4) (the dashboard copies are byte-identical to the operator-ui copies)
- **Source**: [preactjs/preact](https://github.com/preactjs/preact) (npm: `preact`)
- **Author**: Jason Miller
- **License**: MIT License
- **Usage**: Same-origin runtime for the operator dashboard, so its tab-scoped bearer token is not exposed to CDN-delivered JavaScript.

**License Text:**

> The MIT License (MIT)
>
> Copyright (c) 2015-present Jason Miller
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

### HTM (template runtime)

**Asset Information:**
- **File(s)**: [`crates/kube/assets/operator-ui/vendor/htm.mjs`](crates/kube/assets/operator-ui/vendor/htm.mjs), [`crates/kube/assets/operator-ui/vendor/htm-preact.mjs`](crates/kube/assets/operator-ui/vendor/htm-preact.mjs), [`crates/aiperf/assets/dashboard/vendor/htm.mjs`](crates/aiperf/assets/dashboard/vendor/htm.mjs), [`crates/aiperf/assets/dashboard/vendor/htm-preact.mjs`](crates/aiperf/assets/dashboard/vendor/htm-preact.mjs) (vendored ESM build and local Preact binding, v3.1.1) (the dashboard copies are byte-identical to the operator-ui copies)
- **Source**: [developit/htm](https://github.com/developit/htm) (npm: `htm`)
- **Author**: Jason Miller
- **License**: Apache License 2.0
- **Usage**: Same-origin template runtime for the operator dashboard.

**License Text:**

> Apache License
> Version 2.0, January 2004
> http://www.apache.org/licenses/
>
> TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION
>
> 1. Definitions.
>
> "License" shall mean the terms and conditions for use, reproduction, and
> distribution as defined by Sections 1 through 9 of this document.
>
> "Licensor" shall mean the copyright owner or entity authorized by the
> copyright owner that is granting the License.
>
> "Legal Entity" shall mean the union of the acting entity and all other
> entities that control, are controlled by, or are under common control with
> that entity. For the purposes of this definition, "control" means (i) the
> power, direct or indirect, to cause the direction or management of such
> entity, whether by contract or otherwise, or (ii) ownership of fifty percent
> (50%) or more of the outstanding shares, or (iii) beneficial ownership of
> such entity.
>
> "You" (or "Your") shall mean an individual or Legal Entity exercising
> permissions granted by this License.
>
> "Source" form shall mean the preferred form for making modifications,
> including but not limited to software source code, documentation source, and
> configuration files.
>
> "Object" form shall mean any form resulting from mechanical transformation
> or translation of a Source form, including but not limited to compiled object
> code, generated documentation, and conversions to other media types.
>
> "Work" shall mean the work of authorship, whether in Source or Object form,
> made available under the License, as indicated by a copyright notice that is
> included in or attached to the work (an example is provided in the Appendix
> below).
>
> "Derivative Works" shall mean any work, whether in Source or Object form,
> that is based on (or derived from) the Work and for which the editorial
> revisions, annotations, elaborations, or other modifications represent, as a
> whole, an original work of authorship. For the purposes of this License,
> Derivative Works shall not include works that remain separable from, or
> merely link (or bind by name) to the interfaces of, the Work and Derivative
> Works thereof.
>
> "Contribution" shall mean any work of authorship, including the original
> version of the Work and any modifications or additions to that Work or
> Derivative Works thereof, that is intentionally submitted to Licensor for
> inclusion in the Work by the copyright owner or by an individual or Legal
> Entity authorized to submit on behalf of the copyright owner. For the
> purposes of this definition, "submitted" means any form of electronic,
> verbal, or written communication sent to the Licensor or its representatives,
> including but not limited to communication on electronic mailing lists, source
> code control systems, and issue tracking systems that are managed by, or on
> behalf of, the Licensor for the purpose of discussing and improving the Work,
> but excluding communication that is conspicuously marked or otherwise
> designated in writing by the copyright owner as "Not a Contribution."
>
> "Contributor" shall mean Licensor and any individual or Legal Entity on
> behalf of whom a Contribution has been received by Licensor and subsequently
> incorporated within the Work.
>
> 2. Grant of Copyright License. Subject to the terms and conditions of this
> License, each Contributor hereby grants to You a perpetual, worldwide,
> non-exclusive, no-charge, royalty-free, irrevocable copyright license to
> reproduce, prepare Derivative Works of, publicly display, publicly perform,
> sublicense, and distribute the Work and such Derivative Works in Source or
> Object form.
>
> 3. Grant of Patent License. Subject to the terms and conditions of this
> License, each Contributor hereby grants to You a perpetual, worldwide,
> non-exclusive, no-charge, royalty-free, irrevocable (except as stated in this
> section) patent license to make, have made, use, offer to sell, sell, import,
> and otherwise transfer the Work, where such license applies only to those
> patent claims licensable by such Contributor that are necessarily infringed by
> their Contribution(s) alone or by combination of their Contribution(s) with
> the Work to which such Contribution(s) was submitted. If You institute patent
> litigation against any entity (including a cross-claim or counterclaim in a
> lawsuit) alleging that the Work or a Contribution incorporated within the Work
> constitutes direct or contributory patent infringement, then any patent
> licenses granted to You under this License for that Work shall terminate as of
> the date such litigation is filed.
>
> 4. Redistribution. You may reproduce and distribute copies of the Work or
> Derivative Works thereof in any medium, with or without modifications, and in
> Source or Object form, provided that You meet the following conditions:
>
> (a) You must give any other recipients of the Work or Derivative Works a copy
> of this License; and
>
> (b) You must cause any modified files to carry prominent notices stating that
> You changed the files; and
>
> (c) You must retain, in the Source form of any Derivative Works that You
> distribute, all copyright, patent, trademark, and attribution notices from the
> Source form of the Work, excluding those notices that do not pertain to any
> part of the Derivative Works; and
>
> (d) If the Work includes a "NOTICE" text file as part of its distribution,
> then any Derivative Works that You distribute must include a readable copy of
> the attribution notices contained within such NOTICE file, excluding those
> notices that do not pertain to any part of the Derivative Works, in at least
> one of the following places: within a NOTICE text file distributed as part of
> the Derivative Works; within the Source form or documentation, if provided
> along with the Derivative Works; or, within a display generated by the
> Derivative Works, if and wherever such third-party notices normally appear.
> The contents of the NOTICE file are for informational purposes only and do not
> modify the License. You may add Your own attribution notices within Derivative
> Works that You distribute, alongside or as an addendum to the NOTICE text from
> the Work, provided that such additional attribution notices cannot be
> construed as modifying the License.
>
> You may add Your own copyright statement to Your modifications and may provide
> additional or different license terms and conditions for use, reproduction, or
> distribution of Your modifications, or for any such Derivative Works as a
> whole, provided Your use, reproduction, and distribution of the Work otherwise
> complies with the conditions stated in this License.
>
> 5. Submission of Contributions. Unless You explicitly state otherwise, any
> Contribution intentionally submitted for inclusion in the Work by You to the
> Licensor shall be under the terms and conditions of this License, without any
> additional terms or conditions. Notwithstanding the above, nothing herein
> shall supersede or modify the terms of any separate license agreement you may
> have executed with Licensor regarding such Contributions.
>
> 6. Trademarks. This License does not grant permission to use the trade names,
> trademarks, service marks, or product names of the Licensor, except as
> required for reasonable and customary use in describing the origin of the Work
> and reproducing the content of the NOTICE file.
>
> 7. Disclaimer of Warranty. Unless required by applicable law or agreed to in
> writing, Licensor provides the Work (and each Contributor provides its
> Contributions) on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
> KIND, either express or implied, including, without limitation, any warranties
> or conditions of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
> PARTICULAR PURPOSE. You are solely responsible for determining the
> appropriateness of using or redistributing the Work and assume any risks
> associated with Your exercise of permissions under this License.
>
> 8. Limitation of Liability. In no event and under no legal theory, whether in
> tort (including negligence), contract, or otherwise, unless required by
> applicable law (such as deliberate and grossly negligent acts) or agreed to in
> writing, shall any Contributor be liable to You for damages, including any
> direct, indirect, special, incidental, or consequential damages of any
> character arising as a result of this License or out of the use or inability to
> use the Work (including but not limited to damages for loss of goodwill, work
> stoppage, computer failure or malfunction, or any and all other commercial
> damages or losses), even if such Contributor has been advised of the
> possibility of such damages.
>
> 9. Accepting Warranty or Additional Liability. While redistributing the Work
> or Derivative Works thereof, You may choose to offer, and charge a fee for,
> acceptance of support, warranty, indemnity, or other liability obligations
> and/or rights consistent with this License. However, in accepting such
> obligations, You may act only on Your own behalf and on Your sole
> responsibility, not on behalf of any other Contributor, and only if You agree
> to indemnify, defend, and hold each Contributor harmless for any liability
> incurred by, or claims asserted against, such Contributor by reason of your
> accepting any such warranty or additional liability.
>
> END OF TERMS AND CONDITIONS
>
> APPENDIX: How to apply the Apache License to your work.
>
> To apply the Apache License to your work, attach the following boilerplate
> notice, with the fields enclosed by brackets "[]" replaced with your own
> identifying information. (Don't include the brackets!) The text should be
> enclosed in the appropriate comment syntax for the file format. We also
> recommend that a file or class name and description of purpose be included on
> the same "printed page" as the copyright notice for easier identification
> within third-party archives.
>
> Copyright [yyyy] [name of copyright owner]
>
> Licensed under the Apache License, Version 2.0 (the "License");
> you may not use this file except in compliance with the License.
> You may obtain a copy of the License at
>
> http://www.apache.org/licenses/LICENSE-2.0
>
> Unless required by applicable law or agreed to in writing, software
> distributed under the License is distributed on an "AS IS" BASIS,
> WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
> See the License for the specific language governing permissions and
> limitations under the License.

### Preact Signals (reactive state runtime)

**Asset Information:**
- **File(s)**: [`crates/kube/assets/operator-ui/vendor/signals.mjs`](crates/kube/assets/operator-ui/vendor/signals.mjs), [`crates/kube/assets/operator-ui/vendor/signals-core.mjs`](crates/kube/assets/operator-ui/vendor/signals-core.mjs), [`crates/aiperf/assets/dashboard/vendor/signals.mjs`](crates/aiperf/assets/dashboard/vendor/signals.mjs), [`crates/aiperf/assets/dashboard/vendor/signals-core.mjs`](crates/aiperf/assets/dashboard/vendor/signals-core.mjs) (vendored ESM builds, v2.2.0 and v1.9.0) (the dashboard copies are byte-identical to the operator-ui copies)
- **Source**: [preactjs/signals](https://github.com/preactjs/signals) (npm: `@preact/signals`, `@preact/signals-core`)
- **Author**: Preact Team
- **License**: MIT License
- **Usage**: Same-origin reactive state runtime for the operator dashboard.

**License Text:**

> The MIT License (MIT)
>
> Copyright (c) 2022-present Preact Team
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.


### Chart.js (charting runtime)

**Asset Information:**
- **File(s)**: [`crates/kube/assets/operator-ui/vendor/chart.umd.min.js`](crates/kube/assets/operator-ui/vendor/chart.umd.min.js), [`crates/aiperf/assets/dashboard/vendor/chart.umd.min.js`](crates/aiperf/assets/dashboard/vendor/chart.umd.min.js) (vendored UMD build, v4.5.1) (the dashboard copies are byte-identical to the operator-ui copies)
- **Source**: [chartjs/Chart.js](https://github.com/chartjs/Chart.js) (npm: `chart.js`)
- **Author**: Chart.js Contributors
- **License**: MIT License
- **Usage**: Same-origin chart runtime for the operator dashboard.

**License Text:**

> The MIT License (MIT)
>
> Copyright (c) 2014-2025 Chart.js Contributors
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

### Visual-review skill renderer libraries

**Asset Information:**
- **File(s)**: `.agents/skills/visual-review/assets/vendor/` — `cytoscape-3.33.4.min.js`, `cytoscape-dagre-2.5.0.js`, `dagre-0.8.5.min.js` (vendored verbatim; each project's license file ships alongside as `*.LICENSE`)
- **Source**: [Cytoscape.js](https://github.com/cytoscape/cytoscape.js) 3.33.4, [cytoscape.js-dagre](https://github.com/cytoscape/cytoscape.js-dagre) 2.5.0, [dagre](https://github.com/dagrejs/dagre) 0.8.5; the dagre distribution bundle embeds [graphlib](https://github.com/dagrejs/graphlib) and [lodash](https://github.com/lodash/lodash) 4
- **Author**: The Cytoscape Consortium (Cytoscape.js, cytoscape-dagre); Chris Pettitt (dagre, graphlib); OpenJS Foundation and other contributors (lodash)
- **License**: MIT License (all five)
- **Usage**: Client-side graph layout in the self-contained HTML reviews rendered by the visual-review agent skill; not part of the `aiperf` binary or wheel.

**License Text:**

> MIT License
>
> Copyright (c) 2016-2026, The Cytoscape Consortium (Cytoscape.js; cytoscape-dagre: 2016-2018, 2020, 2022)
> Copyright (c) 2012-2014 Chris Pettitt (dagre, graphlib)
> Copyright OpenJS Foundation and other contributors <https://openjsf.org/> (lodash; based on Underscore.js, copyright Jeremy Ashkenas, DocumentCloud and Investigative Reporters & Editors)
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## Usage Summary

- **Public domain assets** (ShareGPT conversation data) - no legal restrictions on use
- **MIT-licensed assets** (tiktoken encoding data, fzstd zstd decompressor) - permissive, requires copyright notice retention
- **BSD-3-Clause / NCSA-licensed assets** (NumPy `numpy.random` ports) - permissive, requires copyright notice retention
- **PSF-licensed assets** (CPython `random` and `textwrap` module ports and the CPython Unicode non-printable table) - permissive, requires copyright notice retention
- **MIT-licensed code and template ports** (Rich port and tables, Plotly `plotly_white` template, latex2sympy2-extended normalization, wandb protobuf subset) - permissive, requires copyright notice retention
- **MIT-licensed agent-skill assets** (visual-review renderer: Cytoscape.js, cytoscape-dagre, dagre with bundled graphlib and lodash) - permissive, requires copyright notice retention
- **All assets compatible with Apache 2.0** license used by this project
- **No endorsement implied** by original sources

---
*Last updated: August 17, 2026*
