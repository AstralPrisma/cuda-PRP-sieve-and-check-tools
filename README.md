# CUDA PRP: Sieve and Check Tools

[![License: GPL v2+](https://img.shields.io/badge/License-GPLv2%2B-blue.svg)](LICENSE)

A collection of **13 CUDA C++17 tools** for experimental large-integer probable-prime (PRP) testing and GPU sieving across generalized Fermat, Proth/Riesel, factorial/primorial, hyper-Cullen/Woodall, near-Cullen/Woodall, and Catena Siderum families.

Source code is tracked in Git. Prebuilt **Windows x64 (CUDA 13.3)** and **Linux x86-64 (Ubuntu 22.04+, CUDA 12.8, GLIBC 2.34, no CUDA Toolkit required; **NVIDIA Driver R570+ on Linux / R580+ on Windows**)** packages are published as [GitHub Releases](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases).

> [!IMPORTANT]
> A probable-prime (**PRP**) result is **not** a deterministic primality proof. Treat every PRP hit as a candidate requiring independent verification (and a proof tool such as [Cuda-Prime-Prover](https://github.com/AstralPrisma/Cuda-Prime-Prover) / PFGW / PRST when a proof is needed). Sieve outputs list surviving candidates only.

---

## Tool Matrix (`v2026.12.19`)

### PRP Checkers (6)

| Tool | Version | Candidate Form | Notes |
| --- | ---: | --- | --- |
| [`GFPS/`](GFPS/) | **4.11** | `b^(2^n) + 1` (`1 <= n <= 20`) | Half-length negacyclic 3/4-prime NTT (`< 2^30` primes, branchless lazy Montgomery/Shoup), 1-pass shared-memory carry, DFT-merged twist, `BGFNCK2` checkpoints. |
| [`GPRPS/`](GPRPS/) | **2.10** | `k*b^n ± 1` (general base `b >= 2`) | 2-kernel Montgomery fold, fused `scale_w` witness multiply, automatic `b = 2^m -> b = 2` reduction, 4-bit graph batching, `GPRPS` checkpoints. |
| [`PRPS/`](PRPS/) | **2.9** | `k*2^n ± 1` (base-2 specialized) | Unified 4-SM binary; `a^k` + `n`-squaring chain, 2-kernel Montgomery fold, `prst`-verifiable certificates and proof-point dumps. |
| [`GFPPS/`](GFPPS/) | **1.6** | `k*n! ± 1`, `k*n# ± 1`, `k*n!/d ± 1`, `k*n#/q ± 1` | Shared 2.5-convolution half-length Montgomery core (`fast_montgomery_core.cuh`), fused carry resolve/patch, 4-bit graph batching, `GFPPS001`/`GFPPS002` checkpoints. |
| [`GHCWPS/`](GHCWPS/) | **2.0** | `b^n * n^b ± 1` | Shares `fast_montgomery_core.cuh`; adaptive 15/18/21-bit checkpoint radix selection and safe resume. |
| [`CSPS/`](CSPS/) | **1.5** | `∏(x + j*d)^(x + j*d + 1) ± 1` (`d ∈ {1, 2}`) | Catena Siderum PRP checker sharing `fast_montgomery_core.cuh`. |

### GPU Sievers (7)

| Tool | Version | Candidate Form | Notes |
| --- | ---: | --- | --- |
| [`GFNSV/`](GFNSV/) | **1.6** | `b^(2^n) + 1` (even `b`) | Integer-only root-parallel GPU sieve; ordinary-domain stepping, 4-chain ILP, branchless range/parity filter, self-contained v4 SHA-256 checkpoints. |
| [`GHCWSV/`](GHCWSV/) | **1.8** | `b^n * n^b ± 1` (`+1`, `-1`, or `both`) | 2D shared-memory tiled GPU sieve, register gap powers, SM-scaled work batching, optional `primesieve 12.x` runtime loader. |
| [`GNCWSV/`](GNCWSV/) | **1.3.0** | `n*b^n ± 1`, `n*b^(n±1) ± 1` | Generalized Cullen/Woodall and near-Cullen/Woodall sieve with dense + sparse hot-gap GPU paths. |
| [`GPRSV_K/`](GPRSV_K/) | **2.7** | `k*b^n ± 1`, `k*n# ± 1`, `k*n! ± 1` (fixed `n`, range of `k`) | Modular-inverse GPU sieve supporting single signs and twins. |
| [`GPRSV_N/`](GPRSV_N/) | **1.4** | `k*b^n ± 1` (fixed `k`, range of `n`) | Unified 4-SM binary; warp-cooperative shared-memory BSGS discrete-log sieve. |
| [`GFPPSV/`](GFPPSV/) | **1.0** | `k*n! ± 1`, `k*n# ± 1`, `n!/d ± 1`, `n#/q ± 1` | Unified factorial/primorial GPU siever consolidating `GFPDIVSV` and `GPRSV_K` `!`/`#` paths |
| [`GFPDIVSV/`](GFPDIVSV/) | **1.4** | `n!/d ± 1`, `n#/q ± 1` | Multi-chain GPU factorial/primorial single-factor removal sieve with offline GFPPS task export. |
| [`CSSV/`](CSSV/) | **1.5** | Catena Siderum (`step 1` or `2`, `+`/`-`/`both`) | CPU/CUDA sliding-window sieve with independent sign tracking and checked continuation. |

---

## Latest Release: [`v2026.12.17`](docs/releases/v2026.12.17.md)

**3-Pass Fused Top-Group NTT + `SWIZ64` Coalesced Carry across all 6 PRP Checkers & Unified CUDA 13 Toolchain (NVIDIA Driver R580+ required on both Windows and Linux)**, verified with bit-for-bit residue/SHA-256 parity on **RTX 5090 (Ubuntu 22.04, `sm_120`, CUDA 13.0)** and **RTX 4060 Laptop (Windows 11, `sm_89`, CUDA 13.3)**:

- **GFPS 4.8**: 3-pass fused top-group negacyclic NTT (`G ∈ {5..8}`, zero-conflict `C=32` smem) — **+2.5%–+7.1%** faster single-task and **+9.2%** faster 4-way MPS GFN-18 on RTX 5090 (131,412 bits/s 4-way GFN-16); **+4.3%** faster GFN-18 on RTX 4060.
- **PRPS 2.7**: 3-pass fused mixed-radix top-group NTT + `tile_log=12` — **+6.7%–+11.3%** faster on RTX 5090 (`17.90 µs/sq` at `n=2M`, `22.69 µs/sq` at `n=3.5M`); `39.43 µs/sq` at `n=2M` on RTX 4060.
- **GPRPS 2.7 / GHCWPS 1.5 / CSPS 1.3 / GFPPS 1.4**: 3-pass fused mixed-radix top-group NTT + `SWIZ64` coalesced carry — **+20.7%** GHCWPS, **+11.1%** CSPS, **+9.8%** GFPPS, **+3.3%–+6.2%** GPRPS on RTX 5090.
- **All 13 Linux tools** rebuilt on Ubuntu 22.04 + CUDA 13.0.88 (max `GLIBC 2.34`, static `cudart`/`libstdc++`/`libgcc`, no CUDA Toolkit required; **NVIDIA Driver R580+ required**).

---

## Prebuilt Downloads (`v2026.12.17`)

Every package ships for **four native CUDA SM targets**: `sm_86` (Ampere / RTX 30xx), `sm_89` (Ada / RTX 40xx), `sm_100` (Blackwell datacenter), and `sm_120` (Blackwell consumer / RTX 50xx).

- **Linux archives** (`.tar.xz`) are compiled on Ubuntu 22.04.5 with CUDA 12.8.93 (`static` CUDA runtime, `libstdc++`, `libgcc`; max `GLIBC 2.34`; no CUDA Toolkit required). Minimum NVIDIA driver: **R525+** for `sm_86`/`sm_89`, **R570+** for `sm_100`/`sm_120`.
- **Windows archives** (`.zip`) are compiled with CUDA 13.3 + MSVC 2026.
- **`PRPS`** ships a single unified 4-SM executable; the remaining 13 tools ship separate per-SM executables (`<TOOL>_sm_86`, `_sm_89`, `_sm_100`, `_sm_120`).

| Component | Version | Linux x86-64 (CUDA 12.8) | Windows x64 (CUDA 13.3) | Binary Layout |
| --- | ---: | --- | --- | --- |
| **GFPS** | 4.11 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gfps-4.11-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gfps-4.11-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GPRPS** | 2.10 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gprps-2.10-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gprps-2.10-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **PRPS** | 2.9 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/prps-2.9-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/prps-2.9-windows-x86_64-cuda13.3.zip) | Unified 4-SM |
| **GFPPS** | 1.6 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gfpps-1.6-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gfpps-1.6-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GHCWPS** | 2.0 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/ghcwps-2.0-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/ghcwps-2.0-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **CSPS** | 1.5 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/csps-1.5-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/csps-1.5-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GFNSV** | 1.6 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gfnsv-1.6-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gfnsv-1.6-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GHCWSV** | 1.8 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/ghcwsv-1.8-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/ghcwsv-1.8-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GNCWSV** | 1.3.0 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gncwsv-1.3.0-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gncwsv-1.3.0-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GPRSV_K** | 2.7 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gprsv_k-2.7-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gprsv_k-2.7-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GPRSV_N** | 1.4 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gprsv_n-1.4-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gprsv_n-1.4-windows-x86_64-cuda13.3.zip) | Unified 4-SM |
| **GFPPSV** | 1.0 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gfppsv-1.0-linux-x86_64.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gfppsv-1.0-windows-x64.zip) |
| **GFPDIVSV** | 1.4 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gfpdivsv-1.4-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/gfpdivsv-1.4-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **CSSV** | 1.5 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/cssv-1.5-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.19.2/cssv-1.5-windows-x86_64-cuda13.3.zip) | 4 per-SM |

Checksums and build provenance are published alongside every release in `SHA256SUMS`, `manifest.json`, and each archive's `BUILDINFO.txt`.

---

## Quick Start & Verification

Verify checksums and run a quick self-test before starting a long search:

```bash
sha256sum -c SHA256SUMS
./GFPS_sm_89 --selftest
./GPRPS_sm_89 --selftest
./PRPS --selftest
./GFPPS_sm_89 --check '3*5!+1' --verify-cpp-int
./GHCWSV_sm_89 --selftest
```

Example invocations (syntax examples only):

```bash
./GFPS_sm_89 --prp-check-pref 1814570322684094 16 1000
./GPRPS_sm_89 --check '328*799^325799-1'
./GFPPS_sm_89 --check '13*4000!-1' --checkpoint factorial.ckpt
./GFNSV_sm_89 -n16 -b1000000 -B1100000 -P1e12 -o result.gfn
```

> [!NOTE]
> For `GFPS`, consult the [base-limit table](GFPS/README.md#base-limits-by-n) before selecting a search range. Production modes support `1 <= n <= 20`. See [docs/correctness.md](docs/correctness.md) for arithmetic guarantees and result semantics.

---

## Building from Source

Prerequisites: CUDA Toolkit (`nvcc`) supporting your target SM, a C++17 host compiler, Boost.Multiprecision headers (`BOOST_ROOT`), and GMP (`GMP_ROOT` / `libgmp-dev`) for `PRPS`. `GPRSV_K`, `GPRSV_N`, `GNCWSV`, `GHCWSV`, `CSSV`, and `GFPDIVSV` optionally load `primesieve 12.x` at runtime and fall back to a built-in prime generator if absent.

Build all 13 tools across all 4 targets:

```bash
# Linux / WSL2
./scripts/build-all-linux.sh release-assets sm_86 sm_89 sm_100 sm_120
```

```bat
REM Windows (x64 MSVC Developer Command Prompt, with BOOST_ROOT and GMP_ROOT set)
scripts\build-all-windows.bat release-assets sm_86 sm_89 sm_100 sm_120
```

Full build instructions, per-component commands, and release provenance rules are documented in [docs/building.md](docs/building.md) and [docs/releasing.md](docs/releasing.md).

---

## 中文简介

本仓库统一维护与发布 **13 个 CUDA 大整数搜索工具**，覆盖广义费马数（`GFPS` / `GFNSV`）、广义 Proth/Riesel（`GPRPS` / `PRPS` / `GPRSV_K` / `GPRSV_N`）、广义阶乘与素数阶乘及其单因子除法形式（`GFPPS` / `GFPDIVSV`）、广义超 Cullen/Woodall（`GHCWPS` / `GHCWSV`）、广义及近 Cullen/Woodall（`GNCWSV`）以及 Catena Siderum（`CSPS` / `CSSV`）的 GPU 筛分与 PRP 检验。

- 源码位于对应 13 个子目录，预编译的 Windows（CUDA 13.3）与 Linux（Ubuntu 22.04+ / CUDA 13.0 / GLIBC 2.34，免装 CUDA Toolkit；**Windows 与 Linux 统一要求 NVIDIA 驱动 R580+**）程序均在 [GitHub Releases](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases) 发布，覆盖 `sm_86` / `sm_89` / `sm_100` / `sm_120` 四个架构。
- 所有 PRP 检查器均采用精确整数 NTT/CRT 算术并支持断点续算；`PRP` 仅代表通过指定底数的费马可能素数测试，不是确定性素数证明，命中后请使用独立程序复核。

---

## License

Licensed under the **GNU General Public License v2.0 or later** (`GPL-2.0-or-later`). See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
