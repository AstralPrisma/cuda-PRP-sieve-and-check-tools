# CUDA PRP: Sieve and Check Tools

[![License: GPL v2+](https://img.shields.io/badge/License-GPLv2%2B-blue.svg)](LICENSE)

A collection of **13 CUDA C++17 tools** for experimental large-integer probable-prime (PRP) testing and GPU sieving across generalized Fermat, Proth/Riesel, factorial/primorial, hyper-Cullen/Woodall, near-Cullen/Woodall, and Catena Siderum families.

Source code is tracked in Git. Prebuilt **Windows x64 (CUDA 13.3)** and **Linux x86-64 (Ubuntu 22.04+, CUDA 12.8, GLIBC 2.34, no CUDA Toolkit required)** packages are published as [GitHub Releases](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases).

> [!IMPORTANT]
> A probable-prime (**PRP**) result is **not** a deterministic primality proof. Treat every PRP hit as a candidate requiring independent verification (and a proof tool such as [Cuda-Prime-Prover](https://github.com/AstralPrisma/Cuda-Prime-Prover) / PFGW / PRST when a proof is needed). Sieve outputs list surviving candidates only.

---

## Tool Matrix (`v2026.12.6`)

### PRP Checkers (6)

| Tool | Version | Candidate Form | Notes |
| --- | ---: | --- | --- |
| [`GFPS/`](GFPS/) | **4.7** | `b^(2^n) + 1` (`1 <= n <= 20`) | Half-length negacyclic 3/4-prime NTT (`< 2^30` primes, branchless lazy Montgomery/Shoup), 1-pass shared-memory carry, DFT-merged twist, `BGFNCK2` checkpoints. |
| [`GPRPS/`](GPRPS/) | **2.6** | `k*b^n ± 1` (general base `b >= 2`) | 2-kernel Montgomery fold, fused `scale_w` witness multiply, automatic `b = 2^m -> b = 2` reduction, 4-bit graph batching, `GPRPS` checkpoints. |
| [`PRPS/`](PRPS/) | **2.5** | `k*2^n ± 1` (base-2 specialized) | Unified 4-SM binary; `a^k` + `n`-squaring chain, 2-kernel Montgomery fold, `prst`-verifiable certificates and proof-point dumps. |
| [`GFPPS/`](GFPPS/) | **1.3** | `k*n! ± 1`, `k*n# ± 1`, `k*n!/d ± 1`, `k*n#/q ± 1` | Shared 2.5-convolution half-length Montgomery core (`fast_montgomery_core.cuh`), fused carry resolve/patch, 4-bit graph batching, `GFPPS001`/`GFPPS002` checkpoints. |
| [`GHCWPS/`](GHCWPS/) | **1.4** | `b^n * n^b ± 1` | Shares `fast_montgomery_core.cuh`; adaptive 15/18/21-bit checkpoint radix selection and safe resume. |
| [`CSPS/`](CSPS/) | **1.2** | `∏(x + j*d)^(x + j*d + 1) ± 1` (`d ∈ {1, 2}`) | Catena Siderum PRP checker sharing `fast_montgomery_core.cuh`. |

### GPU Sievers (7)

| Tool | Version | Candidate Form | Notes |
| --- | ---: | --- | --- |
| [`GFNSV/`](GFNSV/) | **1.2** | `b^(2^n) + 1` (even `b`) | Integer-only root-parallel GPU sieve; ordinary-domain stepping, 4-chain ILP, branchless range/parity filter, self-contained v4 SHA-256 checkpoints. |
| [`GHCWSV/`](GHCWSV/) | **1.5** | `b^n * n^b ± 1` (`+1`, `-1`, or `both`) | 2D shared-memory tiled GPU sieve, register gap powers, SM-scaled work batching, optional `primesieve 12.x` runtime loader. |
| [`GNCWSV/`](GNCWSV/) | **1.2.0** | `n*b^n ± 1`, `n*b^(n±1) ± 1` | Generalized Cullen/Woodall and near-Cullen/Woodall sieve with dense + sparse hot-gap GPU paths. |
| [`GPRSV_K/`](GPRSV_K/) | **2.4** | `k*b^n ± 1`, `k*n# ± 1`, `k*n! ± 1` (fixed `n`, range of `k`) | Modular-inverse GPU sieve supporting single signs and twins. |
| [`GPRSV_N/`](GPRSV_N/) | **1.1** | `k*b^n ± 1` (fixed `k`, range of `n`) | Unified 4-SM binary; warp-cooperative shared-memory BSGS discrete-log sieve. |
| [`GFPDIVSV/`](GFPDIVSV/) | **1.2** | `n!/d ± 1`, `n#/q ± 1` | Multi-chain GPU factorial/primorial single-factor removal sieve with offline GFPPS task export. |
| [`CSSV/`](CSSV/) | **1.3** | Catena Siderum (`step 1` or `2`, `+`/`-`/`both`) | CPU/CUDA sliding-window sieve with independent sign tracking and checked continuation. |

---

## Latest Release: [`v2026.12.6`](docs/releases/v2026.12.6.md)

**Breadth-first GPU performance overhaul across 7 components** (`GFPS 4.7`, `GPRPS 2.6`, `GFPPS 1.3`, `GHCWPS 1.4`, `CSPS 1.2`, `GFNSV 1.2`, `GHCWSV 1.5`), verified with bit-for-bit residue/SHA-256 parity on both **RTX 4060 Laptop (Windows, `sm_89`)** and **RTX 5090 (Linux, `sm_120`)**:

- **GFPS 4.7**: 4 primes strictly `< 2^30` (branchless lazy Montgomery/Shoup), 1-pass shared-memory carry (eliminating 20–80 MB of `S128` global buffers), DFT-merged twist/untwist, and SM-aware outer launches — **1.66×–2.84×** faster on RTX 4060 and **1.40×–3.25×** faster on RTX 5090 (GFN-16 through GFN-20).
- **GPRPS 2.6**: Fused `scale_w` witness multiply inside `crt_mont_fold_general_kernel` (0 extra kernels for 1-bits), 4-bit graph batching, automatic `b = 2^m -> b = 2` reduction (**1.65×–1.70×**), fix for `5793 <= b <= 16384` fallback (**2.43×–2.84×**), and optimal `tile4096`/SM-aware launches (**1.23×–1.26×** on general `b > 2`).
- **GFPPS 1.3 / GHCWPS 1.4 / CSPS 1.2**: Shared `fast_montgomery_core.cuh` adds fused single-block carry resolve/patch, transparent 4-bit CUDA Graph batching, optimal `tile4096` selection, and SM-aware outer threadblocks — **1.06×–1.18×** across both GPUs.
- **GFNSV 1.2**: Ordinary-domain root stepping (half the Montgomery multiplications), 4-chain ILP, and 3-line branchless pair-parity range filtering — **1.98×–2.20×** faster on RTX 4060 and **2.07×–2.08×** faster on RTX 5090 (**1.52 trillion roots/s**).
- **GHCWSV 1.5**: 2D shared-memory candidate tiling (`tile = 1024`), register gap powers (zero local-memory spills), `n < p` fast modulo skip, `b = 2` 2-mul fast path, and SM-scaled batching — **1.11×–1.59×** on RTX 4060 and **1.53×–2.25×** on RTX 5090.

See [`CHANGELOG.md`](CHANGELOG.md) and [`docs/releases/`](docs/releases/) for complete release history.

---

## Prebuilt Downloads (`v2026.12.6`)

Every package ships for **four native CUDA SM targets**: `sm_86` (Ampere / RTX 30xx), `sm_89` (Ada / RTX 40xx), `sm_100` (Blackwell datacenter), and `sm_120` (Blackwell consumer / RTX 50xx).

- **Linux archives** (`.tar.xz`) are compiled on Ubuntu 22.04.5 with CUDA 12.8.93 (`static` CUDA runtime, `libstdc++`, `libgcc`; max `GLIBC 2.34`; no CUDA Toolkit required). Minimum NVIDIA driver: **R525+** for `sm_86`/`sm_89`, **R570+** for `sm_100`/`sm_120`.
- **Windows archives** (`.zip`) are compiled with CUDA 13.3 + MSVC 2026.
- **`PRPS`** and **`GPRSV_N`** ship a single unified 4-SM executable; the remaining 11 tools ship separate per-SM executables (`<TOOL>_sm_86`, `_sm_89`, `_sm_100`, `_sm_120`).

| Component | Version | Linux x86-64 (CUDA 12.8) | Windows x64 (CUDA 13.3) | Binary Layout |
| --- | ---: | --- | --- | --- |
| **GFPS** | 4.7 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gfps-4.7-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gfps-4.7-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GPRPS** | 2.6 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gprps-2.6-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gprps-2.6-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **PRPS** | 2.5 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/prps-2.5-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/prps-2.5-windows-x86_64-cuda13.3.zip) | Unified 4-SM |
| **GFPPS** | 1.3 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gfpps-1.3-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gfpps-1.3-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GHCWPS** | 1.4 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/ghcwps-1.4-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/ghcwps-1.4-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **CSPS** | 1.2 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/csps-1.2-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/csps-1.2-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GFNSV** | 1.2 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gfnsv-1.2-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gfnsv-1.2-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GHCWSV** | 1.5 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/ghcwsv-1.5-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/ghcwsv-1.5-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GNCWSV** | 1.2.0 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gncwsv-1.2.0-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gncwsv-1.2.0-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GPRSV_K** | 2.4 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gprsv_k-2.4-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gprsv_k-2.4-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GPRSV_N** | 1.1 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gprsv_n-1.1-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gprsv_n-1.1-windows-x86_64-cuda13.3.zip) | Unified 4-SM |
| **GFPDIVSV** | 1.2 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gfpdivsv-1.2-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/gfpdivsv-1.2-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **CSSV** | 1.3 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/cssv-1.3-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.6/cssv-1.3-windows-x86_64-cuda13.3.zip) | 4 per-SM |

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

- 源码位于对应 13 个子目录，预编译的 Windows（CUDA 13.3）与 Linux（Ubuntu 22.04+ / CUDA 12.8 / GLIBC 2.34，免装 CUDA Toolkit）程序均在 [GitHub Releases](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases) 发布，覆盖 `sm_86` / `sm_89` / `sm_100` / `sm_120` 四个架构。
- 所有 PRP 检查器均采用精确整数 NTT/CRT 算术并支持断点续算；`PRP` 仅代表通过指定底数的费马可能素数测试，不是确定性素数证明，命中后请使用独立程序复核。

---

## License

Licensed under the **GNU General Public License v2.0 or later** (`GPL-2.0-or-later`). See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
