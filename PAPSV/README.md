# Prime Arithmetic Progression Siever (PAPSV 1.4)

High-speed CUDA pairing sieve for 3-term and 4-term Prime Arithmetic Progressions (`AP-3` / `AP-4`) constructed from tables of known Proth (`k*2^n + 1`) or Riesel (`k*2^n - 1`) primes.

## Key Features

- **On-GPU 3-Stage Deterministic Baillie–PSW Prime Generator**: Generates all sieve primes up to `2^62 - 1` directly on the GPU (`gfp_bpsw_gpu.cuh`) with zero H2D prime transfer and **< 1% of 1 CPU core** active (< 0.1% at `1e10–1e12`), eliminating host CPU bottlenecks on high-SM GPUs such as RTX 4090 / RTX 5090.
- **2-Pass Zero-Write Warp-Lockstep Hash/Bloom Architecture**: Evaluates all valid `(P, Q)` pairs in `O(M_p + ceil(M_p/512) * M_q)` per prime instead of `O(M_p * M_q)`, achieving **3.87M primes/s** (`1e10`) and **3.68M primes/s** (`1e12`) on RTX 4090 (0 B local spill across all 29 kernels on `sm_86/89/100/120`).
- **Portable `.txt` Ctrl+C Save, Auto-Save & Direct `.txt` Resume (`v1.3`)**:
  - Pressing `Ctrl+C` (`SIGINT`/`SIGTERM`) finishes the current GPU batch and atomically writes the survivors `.txt` with `p_done=<depth> status=PAUSED`.
  - Periodic atomic `.txt` auto-save (`--save-sec 300` by default) protects long runs against power loss.
  - Re-running the **exact same command** with `--resume` resumes seamlessly from the `.txt` file, compacts dead `P`/`Q` rows automatically, and supports extending `--pmax` without resieving earlier ranges.

## Quick Start

```sh
# Built-in 7-suite CPU-vs-GPU exactness & AP-3/AP-4 selftest
./PAPSV_sm_89 --selftest

# Start or resume an AP-3 Proth sieve (1.071M-1.35M digits, >=50% Proth proof, p <= 1e11)
./PAPSV_sm_89 \
  --tsv ./proth_ge320k_u64k.tsv \
  --family proth \
  --min-digits 1071122 --max-digits 1350000 \
  --proof-frac 0.5 --modes mid,right --sort recent \
  --pmin 5 --pmax 100000000000 \
  --save-sec 300 \
  --out ./paps_proth_b1.txt \
  --resume
```

To pause, press `Ctrl+C` once. To resume, re-run the same command. To sieve deeper (e.g. from `1e11` to `1e12`), keep `--out` and `--resume` unchanged and raise `--pmax`.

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

`PAPSV` 是与 [`PAPS`](../PAPS/) 配套的 CUDA 高速配对筛子，支持从 Proth/Riesel 素数表直接筛出满足可证明阈值的百万位级 AP-3（及可选 AP-4）候选。内置片上确定性 64-bit Baillie–PSW 素数生成器，无需外部 `primesieve` 动态库、几乎零 CPU 占用（5090/4090 无 CPU 瓶颈）。`v1.3` 支持 `Ctrl+C` 原子保存 `.txt`、定时自动存盘（`--save-sec 300`），以及直接从 `.txt` 续筛和无损加深 `--pmax`（全程使用带 `--resume` 的同一条命令即可）。
