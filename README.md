# CUDA PRP: Sieve and Check Tools

[![License: GPL v2+](https://img.shields.io/badge/License-GPLv2%2B-blue.svg)](LICENSE)

A collection of **16 CUDA C++17 tools** for experimental large-integer probable-prime (PRP) testing, deterministic proof acceleration, and GPU sieving across generalized Fermat, Proth/Riesel, factorial/primorial, hyper-Cullen/Woodall, near-Cullen/Woodall, Catena Siderum, and Prime Arithmetic Progression (AP-3/AP-4) families.

Source code is tracked in Git. Prebuilt **Windows x64 (CUDA 13.3)** and **Linux x86-64 (Ubuntu 22.04+, CUDA 12.8, GLIBC 2.34, no CUDA Toolkit required; NVIDIA Driver R570+ on Linux / R580+ on Windows)** packages are published as [GitHub Releases](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases).

> [!IMPORTANT]
> A probable-prime (**PRP**) result is **not** a deterministic primality proof (unless explicitly upgraded by a deterministic prover such as `PAPS --prove`). Treat every PRP hit as a candidate requiring independent verification. Sieve outputs list surviving candidates only.

---

## Tool Matrix (`v2026.12.25`)

### PRP Checkers (7)

| Tool | Version | Candidate Form | Notes |
| --- | ---: | --- | --- |
| [`GFPS/`](GFPS/) | **4.11** | `b^(2^n) + 1` (`1 <= n <= 20`) | Half-length negacyclic 3/4-prime NTT (`< 2^30` primes, branchless lazy Montgomery/Shoup), 1-pass shared-memory carry, DFT-merged twist, `BGFNCK2` checkpoints. |
| [`GPRPS/`](GPRPS/) | **2.10** | `k*b^n ± 1` (general base `b >= 2`) | 2-kernel Montgomery fold, fused `scale_w` witness multiply, automatic `b = 2^m -> b = 2` reduction, 4-bit graph batching, `GPRPS` checkpoints. |
| [`PRPS/`](PRPS/) | **3.1** | `k*2^n ± 1` (base-2 specialized) | Unified 4-SM binary; 2-Prime/3-Prime smart alternating NTT engine (`kP2=880803841`), 3-plane fused 40-bit `DIT+CRT3` relaxed absorber fold, `prps_v5|` hardware-adaptive autotuner, GPU Shamir `prst` proof compression, cross-mode `GSRPCK1` checkpoints. |
| [`GFPPS/`](GFPPS/) | **1.7.1** | `k*n! ± 1`, `k*n# ± 1`, `k*n!/d ± 1`, `k*n#/q ± 1` | Balanced-signed 2.5-Conv half-length Montgomery core (`fast_montgomery_core.cuh`), hybrid `3pass` carry-fused NTT, 16k-bit graph batching, `GFPPS001`/`GFPPS002` checkpoints. |
| [`GHCWPS/`](GHCWPS/) | **2.0** | `b^n * n^b ± 1` | 1.0-Conv multi-limb `D = n^b * b^r` engine (`ghcwps_1conv.cuh`) with `GHCW1C01` checkpoints and fallback to `fast_montgomery_core.cuh`. |
| [`CSPS/`](CSPS/) | **2.0.2** | `∏(x + j*d)^(x + j*d + 1) ± 1` (`d ∈ {1, 2}`) | Catena Siderum PRP checker sharing `fast_montgomery_core.cuh`. |
| [`PAPS/`](PAPS/) | **1.2.1** | `k1*2^n1 ± k2*2^n2 ± 1` (sparse AP-3 trinomial) | 1.0-Conv weighted IBDWT 3-pass sliding-CRT NTT (**2.24x–2.47x** over 2.5-Conv), built-in Proth/LLR/BLS deterministic prover (`--prove`), `PAPS001` checkpoints, K-way MPS autotuner. |

### GPU Sievers (9)

| Tool | Version | Candidate Form | Notes |
| --- | ---: | --- | --- |
| [`GFNSV/`](GFNSV/) | **1.6** | `b^(2^n) + 1` (even `b`) | Integer-only root-parallel GPU sieve; ordinary-domain stepping, 4-chain ILP, branchless range/parity filter, self-contained v4 SHA-256 checkpoints. |
| [`GHCWSV/`](GHCWSV/) | **1.8** | `b^n * n^b ± 1` (`+1`, `-1`, or `both`) | 2D shared-memory tiled GPU sieve, register gap powers, SM-scaled work batching, optional `primesieve 12.x` runtime loader. |
| [`GNCWSV/`](GNCWSV/) | **1.3.0** | `n*b^n ± 1`, `n*b^(n±1) ± 1` | Generalized Cullen/Woodall and near-Cullen/Woodall sieve with dense + sparse hot-gap GPU paths. |
| [`GPRSV_K/`](GPRSV_K/) | **2.8** | `k*b^n ± 1` (fixed `n`, range of `k`) | Modular-inverse GPU sieve with on-GPU deterministic BPSW, Compact16 2 B/prime pinned H2D streaming, and steady-state GPU/CPU prime-gen auto-probe. |
| [`GPRSV_N/`](GPRSV_N/) | **1.4** | `k*b^n ± 1` (fixed `k`, range of `n`) | Separate 4-SM binaries; warp-cooperative shared-memory BSGS discrete-log sieve. |
| [`GFPPSV/`](GFPPSV/) | **1.1** | `k*n! ± 1`, `k*n# ± 1`, `n!/d ± 1`, `n#/q ± 1` | Unified factorial/primorial GPU siever consolidating `GFPDIVSV` and `GPRSV_K` `!`/`#` paths with Reverse-Horner 64-bit PTX REDC & on-GPU BPSW. |
| [`GFPDIVSV/`](GFPDIVSV/) | **1.5** | `n!/d ± 1`, `n#/q ± 1` | Multi-chain GPU factorial/primorial single-factor removal sieve with offline GFPPS task export. |
| [`CSSV/`](CSSV/) | **2.0** | Catena Siderum (`step 1` or `2`, `+`/`-`/`both`) | CPU/CUDA sliding-window sieve with independent sign tracking and checked continuation. |
| [`PAPSV/`](PAPSV/) | **2.0** | AP-3 / AP-4 pairs from Proth/Riesel prime tables | 2-pass zero-write warp-lockstep pairing sieve (`O(M_p + ceil(M_p/512)*M_q)`), on-GPU deterministic BPSW (`< 1%` CPU), atomic `.txt` Ctrl+C pause, auto-save & direct `.txt` `--resume`. |

---

## Latest Release: [`v2026.12.25`](docs/releases/v2026.12.25.md)

**PRPS 3.1 (2-Prime / 3-Prime Smart Alternating Engine) + PRPS FP64 v3.2 (V100 Lockstep Batch)**:

- **`PRPS 3.1`**: Adds native 3-prime 64-bit limb (`uint64_t`) NTT (`kP2=880803841, g=26`) alongside the zero-regression 2-prime path, 3-plane fused `DIT+CRT3` + 40-bit (`r0[lo32]+s_hi8[hi8]`) relaxed absorber fold (**-58.3%** DIT→Fold traffic, `0` spill on all 529 `sm_120` kernels & all active hot kernels), `(k, crem)` fold split supporting `crem >= 32` & `D < 2^60`, `--force-primes <auto|2|3>`, cross-mode `GSRPCK1` checkpoints, and `prps_v5|` `sm_count`-scaled MPS autotuner. On 575 W RTX 5090 (MPS `A→B→C→C→B→A`): `5.52M` **`93.8k sq/s`** (**`+34.6%`** vs PRPS 3.0, **`+7.5%`** vs kite 0.1.48), `4.50M` **`+26.5%`**, `2.20M` **`+24.2%`**, `3.42M` **`+6.6%`**, with zero regression on 2-prime peak ranges (`1.286M / 1.90M / 10.0M`).
- **`PRPS/fp64-proto v3.2`**: Production V100 (`sm_70`) FP64 IBDWT Riesel engine with zero-spin host sync (`cudaDeviceScheduleBlockingSync`), heterogeneous lockstep batching + per-slot 512-pt `prst` proof export (`--batch-check` + `--batch-proof-dir`), and `--plan-batch`.

**PRPS 3.0 Engine Overhaul + Prime-Residue Absorber Self-Healing & GPRSV_K 2.8 Compact16 H2D Streaming**, verified on **RTX 5090 / RTX 4090 (Linux CUDA 12.8)** and **RTX 4060 Laptop (Windows CUDA 13.3 + WSL2 CUDA 12.8)** with byte-exact `prst` certificate verification:

- **`PRPS 3.0`**: Full 3-pass fused NTT + zero-SMEM carry-absorber fold (`absorber-4k`, 0 B local spill across all 4 SM targets) + GPU-resident Shamir multi-exp certificate compression (`PRPS_CERT` / `PRPS_PROOFNOTES` byte-identical to `prst -proof build 512`), **plus critical dual-layer prime-residue absorber fix**: last 64 squarings run in exact 5-kernel `FastCarryMap` mode (zero overhead, eliminates deterministic absorber trips on sparse real-prime Montgomery residues `(D-a)*R - 1` and `±R`), backed by automatic mid-chain snapshot rollback & `PRPS_CERT` exact-5k self-healing, `finalize_pending_carries()` sticky-fail check fix, and CLI default witness unified to `3`. Verified on real prime `1225*2^1317269-1` (`res64=0000000000000001`, byte-exact vs `PRPS_NO_ABSORBER=1` & `prst -proof build 512`).
- **`GPRSV_K 2.8`**: Added `Compact16` (`2 B/prime`, 128-prime chunks) pinned H2D streaming with automatic raw fallback (4x lower host-to-device bandwidth) and steady-state GPU BPSW vs CPU `primesieve` auto-probe; `0 B` spill across all 4 SM targets, `--selftest` 17,929/17,929 PASS on both Linux & Windows.
- All other 14 tools retain their verified `v2026.12.24` builds unchanged.

---

## Prebuilt Downloads (`v2026.12.25`)

Every package ships for **four native CUDA SM targets**: `sm_86` (Ampere / RTX 30xx), `sm_89` (Ada / RTX 40xx), `sm_100` (Blackwell datacenter), and `sm_120` (Blackwell consumer / RTX 50xx).

- **Linux archives** (`.tar.xz`) are compiled on Ubuntu 22.04.5 with CUDA 12.8.93 (`static` CUDA runtime, `libstdc++`, `libgcc`; max `GLIBC 2.34`; no CUDA Toolkit required). Minimum NVIDIA driver: **R525+** for `sm_86`/`sm_89`, **R570+** for `sm_100`/`sm_120`.
- **Windows archives** (`.zip`) are compiled with CUDA 13.3 + MSVC 19.51.
- **`PRPS`** ships a single unified 4-SM executable; the remaining 15 tools ship separate per-SM executables (`<TOOL>_sm_86`, `_sm_89`, `_sm_100`, `_sm_120`).

| Component | Version | Linux x86-64 (CUDA 12.8) | Windows x64 (CUDA 13.3) | Binary Layout |
| --- | ---: | --- | --- | --- |
| **GFPS** | 4.11 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gfps-4.11-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gfps-4.11-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GPRPS** | 2.10 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gprps-2.10-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gprps-2.10-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **PRPS** | 3.0 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/prps-3.0-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/prps-3.0-windows-x86_64-cuda13.3.zip) | Unified 4-SM |
| **GFPPS** | 1.7.1 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gfpps-1.7.1-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gfpps-1.7.1-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GHCWPS** | 2.0 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/ghcwps-2.0-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/ghcwps-2.0-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **CSPS** | 2.0.2 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/csps-2.0.2-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/csps-2.0.2-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **PAPS** | 1.2.1 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/paps-1.2.1-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/paps-1.2.1-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GFNSV** | 1.6 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gfnsv-1.6-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gfnsv-1.6-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GHCWSV** | 1.8 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/ghcwsv-1.8-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/ghcwsv-1.8-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GNCWSV** | 1.3.0 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gncwsv-1.3.0-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gncwsv-1.3.0-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GPRSV_K** | 2.8 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gprsv_k-2.8-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gprsv_k-2.8-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GPRSV_N** | 1.4 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gprsv_n-1.4-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gprsv_n-1.4-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GFPPSV** | 1.1 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gfppsv-1.1-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gfppsv-1.1-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **GFPDIVSV** | 1.5 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gfpdivsv-1.5-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/gfpdivsv-1.5-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **CSSV** | 2.0 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/cssv-2.0-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/cssv-2.0-windows-x86_64-cuda13.3.zip) | 4 per-SM |
| **PAPSV** | 2.0 | [tar.xz](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/papsv-2.0-linux-x86_64-cuda12.8.tar.xz) | [zip](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases/download/v2026.12.25/papsv-2.0-windows-x86_64-cuda13.3.zip) | 4 per-SM |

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
./PAPS_sm_89 --selftest
./PAPSV_sm_89 --selftest
./GHCWSV_sm_89 --selftest
```

Example invocations (syntax examples only):

```bash
./GFPS_sm_89 --prp-check-pref 1814570322684094 16 1000
./GPRPS_sm_89 --check '328*799^325799-1'
./GFPPS_sm_89 --check '13*4000!-1' --checkpoint factorial.ckpt
./PAPS_sm_89 --check '869*2^3650048+4207*2^1929777+1' --checkpoint paps.ckpt --resume-checkpoint --prove
./GFNSV_sm_89 -n16 -b1000000 -B1100000 -P1e12 -o result.gfn
```

> [!NOTE]
> For `GFPS`, consult the [base-limit table](GFPS/README.md#base-limits-by-n) before selecting a search range. Production modes support `1 <= n <= 20`. See [docs/correctness.md](docs/correctness.md) for arithmetic guarantees and result semantics.

---

## Building from Source

Prerequisites: CUDA Toolkit (`nvcc`) supporting your target SM, a C++17 host compiler, Boost.Multiprecision headers (`BOOST_ROOT`), and GMP (`GMP_ROOT` / `libgmp-dev`) for `PRPS`. `GPRSV_K`, `GPRSV_N`, `GNCWSV`, `GHCWSV`, `CSSV`, `GFPDIVSV`, and `GFPPSV` optionally load `primesieve 12.x` at runtime and fall back to a built-in prime generator if absent; `PAPSV` generates all primes directly on the GPU.

Build all 16 tools across all 4 targets:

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

本仓库统一维护与发布 **16 个 CUDA 大整数搜索工具**，覆盖广义费马数（`GFPS` / `GFNSV`）、广义 Proth/Riesel（`GPRPS` / `PRPS` / `GPRSV_K` / `GPRSV_N`）、广义阶乘与素数阶乘及其单因子除法形式（`GFPPS` / `GFPPSV` / `GFPDIVSV`）、广义超 Cullen/Woodall（`GHCWPS` / `GHCWSV`）、广义及近 Cullen/Woodall（`GNCWSV`）、Catena Siderum（`CSPS` / `CSSV`）以及素数等差数列稀疏三项式（`PAPS` / `PAPSV`）的 GPU 筛分、PRP 检验与确定性证明。

- 源码位于对应 16 个子目录，预编译的 Windows（CUDA 13.3，驱动 R580+）与 Linux（Ubuntu 22.04+ / CUDA 12.8 / GLIBC 2.34，免装 CUDA Toolkit，驱动 R525+ / Blackwell R570+）程序均在 [GitHub Releases](https://github.com/AstralPrisma/cuda-PRP-sieve-and-check-tools/releases) 发布，覆盖 `sm_86` / `sm_89` / `sm_100` / `sm_120` 四个架构。
- 所有 PRP 检查器均采用精确整数 NTT/CRT 算术并支持断点续算；除 `PAPS --prove` 明确输出确定性证明（`PROVED_PRIME`）外，`PRP` 仅代表通过指定底数的费马可能素数测试，命中后请使用独立程序复核。

---

## License

Licensed under the **GNU General Public License v2.0 or later** (`GPL-2.0-or-later`). See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
