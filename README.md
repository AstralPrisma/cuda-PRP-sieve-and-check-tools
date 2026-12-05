# CUDA PRP: sieve and check tools

This repository collects thirteen CUDA programs for experimental large-integer
searches. Source code is tracked in Git. Prebuilt Linux and Windows executables
are published as GitHub Release assets rather than committed to the repository.

## Release history

Newest first.

The **2026-12-05** [v2026.12.5 release](docs/releases/v2026.12.5.md) updates all
thirteen public components to their Dec 2026 versions, rebuilds Windows (CUDA
13.3) and Ubuntu 22.04 / CUDA 12.8 Linux packages for every supported SM target,
and refreshes the version banners and `--version`/`--help`/capability output.
It also fixes the GHCWPS `--version` string (1.2 → 1.3) and the GFPPS internal
version string (1.1 → 1.2).

The **2026-12-02** [v2026.12.2.2 release](docs/releases/v2026.12.2.2.md) rebuilds
every Linux executable on Ubuntu 22.04 with CUDA 12.8.  The runtime, libstdc++
and libgcc are static, the maximum GLIBC symbol is 2.34 and no CUDA Toolkit is
needed; all four SM targets are included.

The **2026-12-02** [v2026.12.2.1 release](docs/releases/v2026.12.2.1.md) refreshes CSPS, CSSV,
GFPPS, GFPS, GHCWPS, GHCWSV, GFPDIVSV, GPRPS, GPRSV_K and GPRSV_N with the
shared 2.5-convolution Montgomery/NTT arithmetic and sieve fast paths.  GFNSV
and GNCWSV are unchanged.

The **2026-12-02** [v2026.12.2 release](docs/releases/v2026.12.2.md) ships PRPS 1.2, which
replaces the base-2 exponentiation path with a folded Montgomery reduction and a
hybrid `{1, 3, 5, 6} × 2^s` two-prime NTT.  Certificates, point dumps and proof
notes keep their format and remain byte-identical to `prst`.  Other tools and
their binaries are unchanged.

The **2026-11-16** [v2026.11.16 release](docs/releases/v2026.11.16.md) adds GPRSV_N 1.1, a CUDA
sieve for `k*b^n+/-1` with a fixed `k` and a variable exponent interval, and
renames GPRSV to GPRSV_K to make the direction explicit (fixed `n`, variable
`k`). GPRSV_K 2.3 itself is unchanged; its v2026.10.29 assets were renamed
accordingly.

The **2026-10-29** [v2026.10.29.2 release](docs/releases/v2026.10.29.2.md) updates GFPDIVSV to1.1
with adaptive batching, persistent prime iterators and bounded producer pipelines.
The **2026-10-29** [v2026.10.29.1 release](docs/releases/v2026.10.29.1.md) introduced GFPDIVSV1.0,
a CUDA sieve for factorial/primorial single-factor removal, with checked
continuation, dual signs and offline GFPPS task conversion.

The **2026-10-29** [v2026.10.29 release](docs/releases/v2026.10.29.md) adds CSPS1.0 and CSSV1.3,
adds exact single-factor-removal inputs to GFPPS1.1, and updates GPRSV_K 2.3 and
GHCWSV1.3. Updated CUDA components retain separate Windows/Linux executables
for sm_86, sm_89, sm_100 and sm_120. GFPS remains the generic variable-index
checker; no fixed-GFN16 specialization is included.

The **2026-09-13** [v2026.09.13 release](docs/releases/v2026.09.13.md) updates GFPS to4.5, GHCWPS to1.2 and GNCWSV to1.2.0. It adds general division simplification, safe adaptive PRP radix selection and multi-mode/sparse-workset sieve scheduling. Other components are unchanged. Performance and physical-GPU coverage are documented per workload, not claimed universally.

The **2026-09-11** [v2026.09.11 release](docs/releases/v2026.09.11.md) adds `--sign both` to GHCWSV 1.1, including sign-preserving checkpoints and conversion. Other seven tools are unchanged.

The **2026-09-10** [v2026.09.10 release](docs/releases/v2026.09.10.md) adds GHCWSV and GHCWPS for `b^n*n^b±1`. Four native GPU targets per platform are provided. The other six tools remain unchanged; their packages are linked from v2026.09.9.

The **2026-09-09** [v2026.09.9 release](docs/releases/v2026.09.9.md) promotes GFPPS's parallel
NTT and exact fused-carry path while retaining component version 1.0. For the
complete 100,001-digit `2*25206!+1` check, controlled before/after measurements
showed 1.64x throughput on RTX 5090/Linux and 1.22x on RTX 4060 Laptop/Windows.
These are within-platform comparisons, not cross-platform speed claims.
The other five tools retain their versions and byte-identical v2026.09.8
executables; GFPS's separate experimental optimization is not promoted.

> [!IMPORTANT]
> A probable-prime (PRP) result is not a deterministic primality proof. Treat a
> PRP hit as a candidate that requires independent verification. A sieve output
> is only a list of survivors; it does not assert that those survivors are
> prime.

## Included tools

| Directory | Version | Purpose |
| --- | ---: | --- |
| [`GFPS/`](GFPS/) | 4.6 | Checks generalized Fermat candidates `b^(2^n)+1` with CUDA NTT arithmetic. |
| [`GPRPS/`](GPRPS/) | 2.5 | Checks generalized Proth/Riesel candidates `k*b^n+1` and `k*b^n-1`. |
| [`PRPS/`](PRPS/) | 2.5 | Checks base-2 Proth/Riesel candidates `k*2^n+1` and `k*2^n-1`, with checkpoint/resume and prst-verifiable certificates. Ships as one unified binary covering every supported SM target; the 2.5 engine uses a 2-kernel Montgomery fold and a hybrid two-prime NTT. |
| [`GFPPS/`](GFPPS/) | 1.2 | Checks factorial/primorial multiplication and exact single-factor-removal candidates. |
| [`GFPDIVSV/`](GFPDIVSV/) | 1.2 | Adaptive CUDA sieve for `n!/d±1` and `n#/q±1`, with checked recovery and offline task conversion. |
| [`CSPS/`](CSPS/) | 1.1 | Checks consecutive/alternate Catena Siderum power-product candidates. |
| [`CSSV/`](CSSV/) | 1.3 | CPU/CUDA sieve for Catena Siderum candidates, with independent signs and checked continuation. |
| [`GFNSV/`](GFNSV/) | 1.1 | GPU-sieves even bases for `b^(2^n)+1`, with single-file continuation and offline task conversion. |
| [`GPRSV_K/`](GPRSV_K/) | 2.4 | Sieves `k*b^n+/-1`, `k*n#+/-1`, and `k*n!+/-1` for a fixed `n` and a `k` interval. |
| [`GPRSV_N/`](GPRSV_N/) | 1.1 | Sieves `k*b^n+/-1` for a fixed `k` over an exponent interval (discrete-log BSGS). |
| [`GNCWSV/`](GNCWSV/) | 1.2.0 | Sieves generalized Cullen/Woodall and near-Cullen/near-Woodall families. |
| [`GHCWSV/`](GHCWSV/) | 1.4 | Sieves generalized hyper-Cullen/Woodall candidates `b^n*n^b±1`. |
| [`GHCWPS/`](GHCWPS/) | 1.3 | Checks the same family with NTT arithmetic and safe checkpoints. |

## 中文简介

本仓库统一发布十三个 CUDA 大整数搜索工具：GFPS 用于广义费马数 PRP
检查，GFNSV 用于广义费马数 GPU 筛选，GPRPS 用于广义 Proth/Riesel
数 PRP 检查，PRPS 用于 base-2 Proth/Riesel 数 PRP 检查（单一通用二进制，可附带证书），GFPPS 用于广义阶乘/素数阶乘数 PRP 检查，GPRSV_K 用于固定
`n`、筛一段 `k` 的 `k*b^n±1` 等数型筛选，GPRSV_N 用于固定 `k`、筛一段指数 `n` 的同类筛选，GNCWSV 用于广义 Cullen/Woodall 与
Near Cullen/Woodall 数型筛选；CSPS/CSSV用于Catena Siderum检验和筛分。
GFPPS支持乘法和精确移除单个因子的除法形式；GFPDIVSV用于单因子移除形式的CUDA筛分。
源码位于十三个同名目录；预编译程序只在
Releases 中发布。`PRP` 不是确定性素数证明，命中后仍须由独立程序复核。

这里的 GFPS 指本仓库中的 generalized-Fermat CUDA checker；其他项目或
历史素数记录中可能存在同缩写但不同的程序。

The checkers use exact integer NTT/CRT arithmetic within their accepted input
ranges. They reject parameters when the available CRT range is insufficient.
This arithmetic guarantee does not change the mathematical meaning of a PRP
test. See [Correctness and result semantics](docs/correctness.md).

For GFPS, consult the [base-limit table](GFPS/README.md#base-limits-by-n)
before selecting a search range. Its actual base ceiling depends on `n`, not
just the `b < 2^63` storage limit. **Current production modes support only
`1 <= n <= 20`; inputs with `n > 20` are not supported.**

GFPS 4.5 retains half-length negacyclic NTT and checked carry batches, and
fuses carry rotation, convergence checking, and RNS export for 100%-duty
batches. PRPS 1.2 specialises GPRPS to base 2 with a simplified `a^k` plus
`n`-squarings chain, prst-verifiable certificates, and checkpoint/resume
that also carries the proof-point dump; its fast path adds a 2-kernel
Montgomery fold and a hybrid two-prime NTT. GPRPS 2.4 uses condition-checked
weighted scans and compact carry
reduction, retaining the exact fallback where required. GFNSV 1.1 provides GPU
sieving with portable single-file recovery, progress/ETA, and optional
efficiency limits; the older CPU GFNSV is not bundled.
GFPPS 1.0 provides general integer Montgomery arithmetic and portable checkpoints
for factorial and primorial PRP checks. Its optimized path splits the two NTT
prime planes and fuses exact carry preprocessing while retaining the complete
carry scan. Its `n#` means the product of primes not exceeding `n`; arithmetic
checkpoints still require an explicit `--checkpoint FILE`. Existing `GFPPS001`
checkpoints remain compatible. See [optimization validation](GFPPS/VALIDATION_optimized_20260909.md).
The component READMEs describe the controls and resume interfaces. Recorded
timings and the limits of validation are in
[September 2026 validation](docs/validation-2026-09.md).

## Prebuilt targets

| Program | Linux x86-64 (Ubuntu 22.04+) | Windows x64 |
| --- | --- | --- |
| GFPDIVSV 1.1 | [CUDA 12.8](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/gfpdivsv-1.1-linux-x86_64-cuda12.8.tar.xz) | [CUDA 13.3](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/gfpdivsv-1.1-windows-x86_64-cuda13.3.zip) |
| GFPPS 1.1 | [CUDA 12.8](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/gfpps-1.1-linux-x86_64-cuda12.8.tar.xz) | [CUDA 13.3](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/gfpps-1.1-windows-x86_64-cuda13.3.zip) |
| CSPS 1.0 | [CUDA 12.8](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/csps-1.0-linux-x86_64-cuda12.8.tar.xz) | [CUDA 13.3](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/csps-1.0-windows-x86_64-cuda13.3.zip) |
| CSSV 1.3 | [CUDA 12.8](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/cssv-1.3-linux-x86_64-cuda12.8.tar.xz) | [CUDA 13.3](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/cssv-1.3-windows-x86_64-cuda13.3.zip) |
| GPRSV_K 2.3 | [CUDA 12.8](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/gprsv_k-2.3-linux-x86_64-cuda12.8.tar.xz) | [CUDA 13.3](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/gprsv_k-2.3-windows-x86_64-cuda13.3.zip) |
| GPRSV_N 1.1 | [CUDA 12.8](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/gprsv_n-1.1-linux-x86_64-cuda12.8.tar.xz) | [CUDA 13.3](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/gprsv_n-1.1-windows-x86_64-cuda13.3.zip) |
| GHCWSV 1.3 | [CUDA 12.8](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/ghcwsv-1.3-linux-x86_64-cuda12.8.tar.xz) | [CUDA 13.3](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/ghcwsv-1.3-windows-x86_64-cuda13.3.zip) |
| GPRPS 2.4 | [CUDA 12.8](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/gprps-2.4-linux-x86_64-cuda12.8.tar.xz) | [CUDA 13.3](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/gprps-2.4-windows-x86_64-cuda13.3.zip) |
| GFPS 4.5 | [CUDA 12.8](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/gfps-4.5-linux-x86_64-cuda12.8.tar.xz) | [CUDA 13.3](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/gfps-4.5-windows-x86_64-cuda13.3.zip) |
| GHCWPS 1.2 | [CUDA 12.8](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/ghcwps-1.2-linux-x86_64-cuda12.8.tar.xz) | [CUDA 13.3](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/ghcwps-1.2-windows-x86_64-cuda13.3.zip) |
| PRPS 1.2 | [CUDA 12.8](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/prps-1.2-linux-x86_64-cuda12.8.tar.xz) | [CUDA 13.3](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.2.2/prps-1.2-windows-x86_64-cuda13.3.zip) |

Each archive includes `SHA256SUMS` and build metadata. The GPRSV_K and GPRSV_N
Linux archives include primesieve 12.x and its BSD license. The PRPS Linux
archive includes the GMP 6.3.0 source it links against, and the Windows
archive carries `libgmp-gw1.dll` next to the executable.

All 2026-12 Linux packages are built on Ubuntu 22.04.5 with CUDA 12.8.93.
They require GLIBC 2.34, depend only on `libm`/`libc` at run time, and need no
CUDA Toolkit on the target machine.  `sm_86`/`sm_89` need NVIDIA driver R525 or
newer; `sm_100`/`sm_120` need R570 or newer.

Release packages are separated by operating system. Each package contains the
native CUDA architectures shown below; select the executable matching the
target GPU.

| CUDA target | GFPS | GPRPS | PRPS | GFPPS | GFNSV | GPRSV_K | GPRSV_N | GNCWSV | GHCWSV | GHCWPS |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sm_86` | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| `sm_89` | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| `sm_100` | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| `sm_120` | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |

Both Linux x86-64 ELF and Windows x64 PE executables are provided. Each file
contains native cubins for the SM target in its filename. CUDA may also embed
PTX for that same target; these packages do not use one universal executable
for all GPU generations. Architectures that have only been cross-compiled are
marked as such in the Release notes; only `sm_89` was runtime-tested for the
initial public release.

**PRPS is the exception**: it ships one unified executable covering all four
targets, so its package contains a single `PRPS` / `PRPS.exe` and the driver
selects the matching code at run time.

The GFPPS optimization additionally has RTX 5090/Linux (`sm_120`) runtime
evidence, alongside RTX 4060 Laptop/Windows (`sm_89`). This does not extend
runtime coverage to every component, target, or operating-system combination;
consult each artifact's `BUILDINFO.txt` and the release validation notes.

The table describes the build targets for this source tree. Check the version
and validation notes of a downloaded Release: published binaries can be older
than the current source.

After downloading an archive, verify its checksum and, on Linux, make the
executable runnable if necessary:

```bash
sha256sum -c SHA256SUMS
chmod 755 GFPS_sm_89
```

Run a program without a command, or use `-h` for a siever, to display its full
command reference:

```bash
./GFPS_sm_89
./GPRPS_sm_89
./GFPPS_sm_89 --help
./GFNSV_sm_89 --help
./GPRSV_K_sm_89 -h
./GPRSV_N_sm_89 -h
./GNCWSV_sm_89 -h
```

Example checker invocations:

```bash
./GFPS_sm_89 --prp-check-pref 1814570322684094 16 1000
./GPRPS_sm_89 --check '328*799^325799-1'
./GFPPS_sm_89 --check '13*4000!-1' --checkpoint factorial.ckpt
```

The examples illustrate syntax only. They are not claims about the primality of
the displayed numbers.

## Building from source

The programs require a CUDA toolkit supporting the selected architecture and a
C++17 host compiler. GFPS, GPRPS, PRPS, and GFPPS use Boost.Multiprecision headers; the
Windows GFNSV build uses Boost for host-side 128-bit arithmetic. GPRPS, PRPS, and GFPPS use CUB
through the CUDA toolkit. PRPS additionally requires GMP, because it serialises
proof points and certificates with it.

Every tool includes Linux/WSL and Windows build scripts. From the repository
root, for example:

```bash
./GFPS/scripts/build-linux.sh build/linux sm_89
./GPRPS/scripts/build-linux.sh build/linux sm_89
./PRPS/scripts/build-linux.sh build/linux
./GFPPS/scripts/build-linux.sh build/linux sm_89
./GFNSV/scripts/build-linux.sh build/linux sm_89
./GPRSV_K/scripts/build-linux.sh build/linux sm_89
./GPRSV_N/scripts/build-linux.sh build/linux sm_89
./GNCWSV/scripts/build-linux.sh build/linux sm_89
```

```bat
GFPS\scripts\build-windows.bat build\windows sm_89
GPRPS\scripts\build-windows.bat build\windows sm_89
PRPS\scripts\build-windows.bat build\windows
GFPPS\scripts\build-windows.bat build\windows sm_89
GFNSV\scripts\build-windows.bat build\windows sm_89
GPRSV_K\scripts\build-windows.bat build\windows sm_89
GPRSV_N\scripts\build-windows.bat build\windows sm_89
GNCWSV\scripts\build-windows.bat build\windows sm_89
```

Omit the architecture arguments to build all four release targets. GFPS,
GPRPS, PRPS, GFPPS, and Windows GFNSV require Boost headers; set `BOOST_ROOT` to the directory that
contains the `boost` folder. PRPS takes no architecture arguments at all - it
always builds the single unified binary - and needs `GMP_ROOT` pointing at a
directory containing `gmp.h` plus `win64\libgmp-gw1.lib` and
`win64\libgmp-gw1.dll`. The `.bat` launchers call the checked PowerShell
build scripts and use CUDA's MSVC host compiler integration.

See [Building on Linux and Windows](docs/building.md) for prerequisites,
argument conventions, and architecture notes.

To build the full matrix in one command:

```bash
./scripts/build-all-linux.sh release-assets sm_86 sm_89 sm_100 sm_120
```

```bat
scripts\build-all-windows.bat release-assets sm_86 sm_89 sm_100 sm_120
```

GPRSV_K, GPRSV_N and GNCWSV can load `primesieve` dynamically when it is installed. They
retain a built-in prime generator for systems where that optional library is
unavailable.

Builds intended for publication must use the pinned process in
[Releasing](docs/releasing.md). In particular, the build environment, CUDA
version, native architecture, source commit, runtime test status, and generated
SHA-256 digest must be recorded.

## Verification before long runs

At minimum:

```bash
./GFPS_sm_89 --selftest
./GPRPS_sm_89 --selftest
./PRPS --selftest
./GFPPS_sm_89 --check '3*5!+1' --verify-cpp-int
./GFNSV_sm_89 --help
./GPRSV_K_sm_89 --version
./GPRSV_N_sm_89 --version
./GNCWSV_sm_89 --version
```

For expensive searches, preserve checkpoints and logs, independently recheck
PRP hits, and compare known prefix/final residues after changing CUDA code,
compiler versions, or GPU architecture. The project-specific validation matrix
is described in [docs/correctness.md](docs/correctness.md).

## License and attribution

The repository is distributed under the GNU General Public License, version 2
or later (`GPL-2.0-or-later`). See [`LICENSE`](LICENSE). GPRSV_K, GPRSV_N and GNCWSV
contain work derived from the GPLv2-or-later mtsieve/twinsieve implementation. Other
libraries and toolchain components retain their own licenses; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
