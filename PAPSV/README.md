# Prime Arithmetic Progression Siever (PAPSV 2.0)

High-speed CUDA pairing sieve for 3-term and 4-term Prime Arithmetic Progressions (`AP-3` / `AP-4`) constructed from tables of known Proth (`k*2^n + 1`) or Riesel (`k*2^n - 1`) primes.

## Key Features

- **On-GPU 3-Stage Deterministic Baillie-PSW Prime Generator**: Generates all sieve primes up to `2^62 - 1` directly on the GPU (`gfp_bpsw_gpu.cuh`, `64K`-odd Stage-0 tiles, `sm_count * 6` tail-free waves) with zero H2D prime transfer and **< 1% of 1 CPU core** active.
- **v2.0 Mod-3 Bipartite Split + 1-KB/Thread L2-Resident `uint16_t` HT + Batched Deferred Probing**:
  - Splits AP-3 `(P, Q)` along exact `p == q (mod 3)`, shrinking Tier-1 per-thread HT to `512 x uint16_t = 1 KB/thr` (100% L2-resident on RTX 4060 / 4090 / 5090 at `12 warps/SM = 3.0 w/SMSP`), paired with half-width `W=16` `mont62_mul_u32_add1`, 15-`u64` Radix-8 stepping, 2-`IMAD32` lazy bijective hashing, 8-slot register batched HT flushing, branchless `(3,2)` Bloom, `__constant__ c[3]` broadcast, and 1-CTA-per-hit-prime 64-bit SMEM exact Pass-2 emission (`0` host FP).
  - Sustained **`20.83 M primes/s`** (`5.82x` over `v1.4`, up to `21.26 M/s` after dead-Q compaction, `528-559 W` / `87%` compute ceiling) on RTX 5090 (`sm_120`) at `1e10-1e13`, with **0 B local spill** across all 37 kernels on `sm_86/89/100/120`.
- **Portable `.txt` Ctrl+C Save, Auto-Save, Direct `.txt` Resume & Multi-GPU `--merge` (`v2.0`)**:
  - `Ctrl+C` (`SIGINT`/`SIGTERM`) finishes the current GPU batch and atomically writes `p_done=<depth> status=PAUSED`; periodic `--save-sec 300` protects overnight runs; `--resume` / `--resume-txt` is 100% backward compatible with `v1.3`/`v1.4` survivor files.
  - CPU-only **`--merge <f1.txt> <f2.txt> [...] --out <merged.txt>`** computes exact `(mode, p, q)` survivor intersection and prime-parity interval union (with `PARTIAL_GAP` safety and `--strict-contiguous`) for seamless multi-GPU disjoint-range deep sieving.

## Quick Start

```sh
# Built-in 7-suite CPU-vs-GPU exactness, boundary, AP-3/AP-4 & --merge selftest
./PAPSV_sm_120 --selftest

# Start or resume an AP-3 Proth sieve (1.071M-1.35M digits, >=50% Proth proof, p <= 2e13)
./PAPSV_sm_120 \
  --tsv ./proth_ge320k_u64k.tsv \
  --family proth \
  --min-digits 1071122 --max-digits 1350000 \
  --proof-frac 0.5 --modes mid,right --sort recent \
  --pmin 5 --pmax 20000000000000 \
  --save-sec 300 \
  --out ./paps_proth_b1.txt \
  --resume

# Merge two disjoint-range survivor files from multiple GPUs (CPU-only)
./PAPSV_sm_120 --merge ./gpu1_5_to_1600G.txt ./gpu2_1600G_to_20T.txt --strict-contiguous --out ./paps_proth_b1_20T.txt
```

Sieve outputs list surviving candidates only and are **not** primality proofs; test survivors with [`PAPS`](../PAPS/).

## Building from Source

Requires CUDA C++17 (`nvcc`) and Boost.Multiprecision headers (`BOOST_ROOT`). No external `primesieve` runtime library is needed.

```sh
BOOST_ROOT=/path/to/boost ./scripts/build-linux.sh build sm_86 sm_89 sm_100 sm_120
```

```powershell
$env:BOOST_ROOT = "C:\path\to\boost"
.\scripts\build-windows.ps1 -OutputDirectory build sm_86 sm_89 sm_100 sm_120
```

## 中文

`PAPSV 2.0` 是与 [`PAPS`](../PAPS/) 配套的 CUDA 高速配对筛子，支持从 Proth/Riesel 素数表筛出百万位级 AP-3（及可选 AP-4）候选。`v2.0` 经两轮 Roofline/SASS/LOO 深度重构（Mod-3 二分拆分 + 1 KB/线程 100% L2 驻留 `uint16_t` 哈希表 + `12 warps/SM` + 半宽 `W=16` `mont62_mul_u32_add1` + Radix-8 步进 + 8 槽延迟批量探测 + 1-CTA-per-prime SMEM 精确 Pass-2），在 RTX 5090 Tier 1（`1e10–1e13`）实测达 **`20.83 M primes/s`**（实筛压缩后 `21.26 M/s`，较 `v1.4` 提速 **`5.82×`**）；新增纯 CPU `--merge` 支持多卡分段无损合并，100% 向下兼容 `v1.3`/`v1.4` 幸存 `.txt` 续筛。
