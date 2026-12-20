# Prime Arithmetic Progression Search (PAPS 1.2.1)

CUDA 1.0-Convolution sparse trinomial Fermat PRP checker and built-in deterministic primality prover for numbers of the form

`N = k1 * 2^n1 ± k2 * 2^n2 ± 1` (`n1 > n2 >= 1`, `k1, k2 < 2^64`)

and collapsed base-2 Proth/Riesel expressions `k1 * 2^n1 ± 1`, designed for million-digit 3-term Prime Arithmetic Progression (AP-3) searches (`mid = (p + q)/2`, `right = 2p - q`, `left = 2q - p`) formed from known Proth/Riesel primes.

## Key Features

- **1.0-Convolution Weighted IBDWT NTT**: Exploits the exact sparse binary structure `2^n1 ≡ ∓(k2/k1)·2^n2 ∓ 1/k1` via a 3-pass sliding-window CRT carry kernel (`paps_engine.cuh`) — delivering **2.24x–2.47x** real speedup over general 2.5-Conv Montgomery (`GFPPS 1.7`) on 1.1M–1.5M digit candidates (**75.5 cands/hr** on RTX 4090 MPS 6x, `η = 74.8%` Roofline).
- **Zero Register Spills across 4 SMs**: All 223 compiled kernels have **0 B local spill** across `sm_86`, `sm_89`, `sm_100`, `sm_120` (CUDA 12.8 static Linux `max GLIBC_2.34` and CUDA 13.3 Windows).
- **Built-in Deterministic Prover (`--prove`)**: Automatically upgrades passing PRP hits to deterministic proofs using:
  - **Proth / LLR** when `v2(N ∓ 1) >= 50%` of `bits(N)`;
  - **Brillhart–Lehmer–Selfridge (BLS)** `N-1` / `N+1` when `v2 >= 33.34%`;
  - **Konyagin–Pomerance** (`v2 >= 30.5%`, optional).
- **Atomic Checkpointing & MPS Autotuner**: SHA-256 verified `PAPS001` checkpoints (`--checkpoint`, `--resume-checkpoint`) and lockfile-protected K-way startup layout autotuning wired to `PRIMESEEKER_LAYOUT_CACHE` / `PRIMESEEKER_LAYOUT_MODE=mps`.

## Quick Start

```sh
# Built-in 41-case arithmetic, multi-block t>=3 DLB, checkpoint, and prover selftest
./PAPS_sm_89 --selftest

# Check a single AP-3 candidate with atomic checkpointing and deterministic proof on PRP hit
./PAPS_sm_89 --check '869*2^3650048+4207*2^1929777+1' --checkpoint progress.ckpt --resume-checkpoint --prove

# Batch-check a PAPSV survivors file
./PAPS_sm_89 --batch survivors.txt --prove --out prp_hits.txt
```

> [!NOTE]
> Without `--prove` (or when `v2(N ∓ 1)` is below the selected proof threshold), a `PRP` result indicates a passing Fermat probable-prime test only. Always verify discoveries independently.

## Building from Source

Build scripts require CUDA C++17 (`nvcc`) and Boost.Multiprecision headers (`BOOST_ROOT`). Linux release builds target Ubuntu 22.04 / `GLIBC 2.34` with static CUDA and C++ runtimes.

```sh
BOOST_ROOT=/path/to/boost ./scripts/build-linux.sh build sm_86 sm_89 sm_100 sm_120
```

```powershell
$env:BOOST_ROOT = "C:\path\to\boost"
.\scripts\build-windows.ps1 -OutputDirectory build sm_86 sm_89 sm_100 sm_120
```

## 中文

`PAPS` 是面向百万位级三项素数等差数列（AP-3，由已知 Proth / Riesel 素数构造 `k1*2^n1 ± k2*2^n2 ± 1`）的 **1.0-Conv 稀疏三项式 CUDA PRP 检验器与内置确定性素性证明器**。相较通用 2.5-Conv Montgomery 引擎快 **2.24x–2.47x**，全 4-SM（`sm_86/89/100/120`）223 个内核均实现 0 字节寄存器溢出，支持 `PAPS001` SHA-256 原子断点续算、MPS 并发自动布局缓存，以及命中 PRP 后的 Proth/LLR（≥50%）/ BLS（≥33.34%）确定性证明。配套高速 GPU 配对筛子为 [`PAPSV`](../PAPSV/)。
