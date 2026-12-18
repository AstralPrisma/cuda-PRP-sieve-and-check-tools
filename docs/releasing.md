# Releasing

The repository stores source code and documentation. Linux binaries belong in
GitHub Releases and must not be committed to the main Git history. This applies
to both Linux executables and Windows `.exe` files.

## Versioning

The tools have independent component versions:

| Tool | Current component version |
| --- | ---: |
| GFPS | 4.11 |
| GPRPS | 2.9 |
| PRPS | 2.9 |
| GFPPS | 1.6 |
| GFNSV | 1.6 |
| GPRSV_K | 2.6 |
| GPRSV_N | 1.3 |
| GNCWSV | 1.2.2 |
| GHCWSV | 1.7 |
| GHCWPS | 1.7 |
| CSPS | 1.5 |
| CSSV | 1.5 |
| GFPDIVSV | 1.4 |

These values must match the `$versions` table in `scripts/package-release.ps1`,
which is the authority the packager actually uses.

The v2026.09.12 release updates only GHCWSV to 1.2. It publishes two new
component/platform packages (four native targets each), a full tagged source
archive, and checksums/provenance. The seven other components retain their
previously published artifacts. Use `-Tools GHCWSV` for selective packaging.

The v2026.09.10 release adds the two hyper-Cullen/Woodall tools. It publishes
four new component/platform packages and a full tagged source archive. The
six unchanged tools are linked to their v2026.09.9 packages, not represented
as newly compiled. For selective packaging, pass `-Tools GHCWSV,GHCWPS`;
the default full-matrix packager now expects all eight tools. Optional
primesieve shared libraries must be separately recorded with hashes/licenses
and installed under `bin/lib/` for the GHCWSV executable-relative loader.

Use a suite tag such as `v2026.09.9` for a coordinated repository release and
list all six component versions in its notes. Increment the final field for a
rebuild or packaging correction that does not change every component.

For v2026.09.9, only GFPPS changes: its eight platform/SM binaries use the
optimized 1.0 build. The other 40 binaries are reused from v2026.09.8, with
byte-identical artifacts and unchanged component source/header hashes.
Retain their actual original compiler and runtime-test evidence and record
`reused_from` in build metadata; do not describe the suite as 48 new builds.

GFPPS's Linux binaries use a pinned Ubuntu 22.04-compatible host environment
and static C++/GCC/CUDA runtimes. glibc is not statically linked. Inspect the
actual dynamic dependencies and maximum required GLIBC symbol version rather
than assuming that static C++ libraries remove the Linux ABI floor. This
change does not alter the compatibility of the other reused Linux binaries.
For optimization-path tests, Windows `sm_89` and Linux `sm_120` have matching
hardware evidence; every final artifact still needs its own explicit runtime
status. Record cross-compilation as such, even for the other OS of a tested SM.

Separate distribution policy: PRPNet website client ZIPs contain the checkers
and networking/control scripts, not bundled sieve programs or sieve sources.
Sieve programs remain available through this repository's GitHub Releases.
Do not apply the website exclusion to this full six-tool GitHub release.

## Pre-release checklist

1. Start from a clean tagged commit.
2. Confirm the component version printed by each executable matches the release
   notes.
3. Confirm all source files carry the intended `GPL-2.0-or-later` notice and
   preserve upstream attribution.
4. Search for credentials, private service URLs, checkpoints, candidate files,
   logs, tuning caches, and absolute local paths.
5. Run the full matrix in [correctness.md](correctness.md).
6. Build in a pinned environment and record:
   - source commit and source SHA-256;
   - CUDA toolkit and nvcc versions;
   - host compiler and operating-system image;
   - target SM;
   - complete compiler flags;
   - whether the artifact was runtime-tested on matching hardware.
7. Inspect dynamic dependencies and required `GLIBC`, `GLIBCXX`, and `CXXABI`
   symbol versions. Build in the oldest supported pinned environment rather
   than silently requiring the maintainer's current distribution.
8. Verify the embedded cubin target with `cuobjdump --list-elf`.
9. Generate a manifest and SHA-256 checksums after packaging.

## Build matrix

The intended release architecture names are:

```text
sm_86
sm_89
sm_100
sm_120
```

Current prepared coverage is:

| Tool | `sm_86` | `sm_89` | `sm_100` | `sm_120` |
| --- | :---: | :---: | :---: | :---: |
| GFPS | built | built | built | built |
| GPRPS | built | built | built | built |
| PRPS (unified, covers all four) | built | built | built | built |
| GFPPS | built | built | built | built |
| GFNSV | built | built | built | built |
| GPRSV_K | built | built | built | built |
| GPRSV_N | built | built | built | built |
| GNCWSV | built | built | built | built |

Do not fill a missing cell by renaming an artifact from another target. Either
cross-compile and validate the requested target or leave it absent and document
the limitation.

GitHub-hosted runners can compile CUDA code without a GPU, but that proves only
the `built` status. A self-hosted matching GPU or a recorded external tester is
required for runtime status.

## Artifact naming

Use lowercase, explicit, sortable names. A component package contains all four
native SM variants for one operating system, except PRPS, whose package holds a
single unified executable that already covers all four targets:

```text
gfps-4.4-linux-x86_64-cuda13.3.tar.xz
gfps-4.4-windows-x86_64-cuda13.3.zip
gprps-2.3-linux-x86_64-cuda13.3.tar.xz
gprps-2.3-windows-x86_64-cuda13.3.zip
prps-1.1-linux-x86_64-cuda13.3.tar.xz
prps-1.1-windows-x86_64-cuda13.3.zip
gfpps-1.0-linux-x86_64-cuda13.3.tar.xz
gfpps-1.0-windows-x86_64-cuda13.3.zip
gfnsv-1.1-linux-x86_64-cuda13.3.tar.xz
gfnsv-1.1-windows-x86_64-cuda13.3.zip
```

Replace `cuda13.3` with the actual toolkit used by that release. Do not use a
marketing GPU-family label in place of the SM target.

Each archive should contain a single top-level directory and include:

```text
<tool>-<version>/
  bin/<tool>_sm_86[.exe]
  bin/<tool>_sm_89[.exe]
  bin/<tool>_sm_100[.exe]
  bin/<tool>_sm_120[.exe]
  README.md
  LICENSE
  THIRD_PARTY_NOTICES.md
  BUILDINFO.txt
```

Both GFNSV archives additionally contain `scripts/gfnsv_to_cands.py` and
`scripts/gfnsv_queue.py`. Keep the two files in the same directory for imports.
Only these allowlisted runtime Python files are copied into binary packages;
local test harnesses, fixtures, caches, and logs are excluded. Python 3.10+
with the standard library is sufficient for offline conversion.

Set executable mode to `0755` before creating a tar archive. Packaging directly
from a Windows-mounted directory can otherwise preserve unsuitable permission
bits. Public builds should omit path-bearing debug/line information and must be
scanned for maintainer-local absolute paths before upload.

The Release should also contain:

```text
SHA256SUMS
manifest.json
cuda-prp-sieve-and-check-tools-v2026.09.9-source.tar.xz
```

GitHub's generated source archives point to the tag, but an explicit source
archive built from the same commit makes binary/source correspondence and GPL
compliance easier to audit.

## Manifest fields

At minimum, `manifest.json` should record for every artifact:

```json
{
  "file": "gfps-4.4-linux-x86_64-cuda13.3.tar.xz",
  "tool": "GFPS",
  "component_version": "4.4",
  "source_commit": "<full commit id>",
  "source_sha256": "<sha256>",
  "artifact_sha256": "<sha256>",
  "cuda_toolkit": "13.3",
  "targets": ["sm_86", "sm_89", "sm_100", "sm_120"],
  "host": "linux-x86_64",
  "runtime_tested_targets": ["sm_89"],
  "test_hardware": "<GPU model>"
}
```

Populate test fields from evidence; never turn `runtime_tested` on merely
because compilation succeeded.

The manifest also includes a `source_files` map for each component. Record the
SHA-256 of every CUDA source and local header, including GFNSV's state codec
and GFPPS's NTT and SHA-256 headers, plus each tool's `console_utf8.hpp`;
hashing only the `.cu` file would miss a checkpoint-header change.

The separate `supporting_files` map records each packaged GFNSV Python helper
as an archive-relative path and SHA-256. Verify these bytes against the tagged
source as well as against the manifest. A nonempty `reused_from` field in the
component/platform build metadata is copied into the manifest and BUILDINFO
to identify earlier binary provenance; original evidence must be preserved.
For example:

```json
{
  "reused_from": {
    "suite_version": "v2026.09.6",
    "source_commit": "<original full commit id>",
    "artifact_sha256": "<original component archive sha256>"
  }
}
```

Reusing a binary is appropriate only after every current component source and
local-header hash matches its original build record and the binary is
byte-identical to the verified earlier artifact. `source_commit` in the new
package identifies the current source archive; `reused_from` identifies its
original build provenance. A documentation-only commit does not change the
component's compiled source bytes.

## Release verification

Before uploading, unpack every archive into a fresh directory and run:

```bash
sha256sum -c SHA256SUMS
file <executable>
ldd <executable>
cuobjdump --list-elf <executable>
```

Then run the applicable `--version`, help, self-test, known-checksum, and small
sieve tests. Confirm that the archive contains no generated checkpoint, factor,
candidate, result, cache, or log file.

Also inspect the explicit source archive: it must contain only intended
tracked source, documentation, and portable tests, with no executables,
credentials, private paths, production data, or temporary artifacts. GPU
validation harnesses tied to maintainer-local environments are not published.
In each GFNSV platform archive, confirm the two Python helpers exist and match
the tagged source byte-for-byte, then run converter help and a synthetic
complete-snapshot dry-run with Python bytecode writes disabled.

After producing raw binaries with the build scripts, record their provenance
in `raw/build-metadata.json` (or pass `-BuildMetadataPath`). The packager
requires one `builds["<TOOL>/<linux|windows>"]` entry for each component/platform:

```json
{
  "builds": {
    "GFPS/linux": {
      "compiler": "<actual host compiler and nvcc versions>",
      "cuda_toolkit": "13.3.33",
      "flags": ["<actual compiler flags>"],
      "source_files": {"src/GFPS.cu": "<sha256>"},
      "test_hardware": "<actual GPU, or empty when not runtime-tested>",
      "binaries": [
        {
          "file": "GFPS_sm_89",
          "sha256": "<sha256>",
          "runtime_tested": false,
          "evidence": "Cross-compiled; device target inspected; no runtime test."
        }
      ]
    }
  }
}
```

The fragment above illustrates the schema, not a complete matrix. Include all
four target records for each of the twelve component/platform entries, and all
local source/header hashes. Mark runtime-tested only after testing that exact
binary or verifying it is byte-identical to a previously tested artifact.
The packager rejects missing provenance or mismatched source/binary hashes;
it never infers test success from an `sm_89` filename. Keep local private paths
out of compiler flags and evidence text because these fields are published.

Then create the twelve component/platform archives, source archive, manifest,
and checksums (15 assets total) with:

```powershell
scripts\package-release.ps1 -SuiteVersion v2026.09.9
```

## Publishing with GitHub CLI

After review, signing, and checksum verification, a maintainer may create the
release with a command shaped like:

```bash
gh auth status
gh release create v2026.09.9 \
  --title 'CUDA PRP: sieve and check tools 2026.09.9' \
  --notes-file release-notes.md \
  release-assets/*
```

This is an example, not an instruction to publish an unreviewed working tree.
After upload, download the assets again and repeat checksum and archive-content
verification.
