# PRPS — Proth/Riesel Prime Seeker (CUDA, v3.1)

Checks candidates of the fixed form **`k*2^n + 1`** (Proth) and
**`k*2^n - 1`** (Riesel) with a Fermat probable-prime test on the GPU, and can
emit a **`prst`-verifiable 512-point certificate and proof notes** for every
check.

PRPS is the base-2 specialisation of [GPRPS](../GPRPS/): the base is fixed at 2
and the exponentiation chain is reduced to `x0 = a^k` followed by `n`
squarings. That is what makes certificates cheap enough to produce on every
run, and it is why one unified binary covers the whole base-2 Proth/Riesel
workload.

## One unified binary

Unlike the sieve tools, PRPS ships as a **single executable containing every
supported SM target** (`sm_86`, `sm_89`, `sm_100`, `sm_120`). The CUDA driver
picks the matching code at run time, so the same file runs on an RTX 30, 40 or
50 series card and on a data-centre part without a per-architecture download.

Both build scripts therefore produce exactly one artifact:

| Platform | Artifact | Runtime dependency |
| --- | --- | --- |
| Windows x64 | `PRPS.exe` | `libgmp-gw1.dll` next to it (NVIDIA Driver R580+, CUDA 13.3) |
| Linux x86-64 | `PRPS` | `libc.so.6` (`GLIBC <= 2.34`), `libm.so.6` (static `cudart`/`libstdc++`/`libgcc`/`libgmp`; NVIDIA Driver R570+) |

No PTX is embedded, so support for a future SM architecture requires a rebuild
(or adding `-gencode arch=compute_120,code=compute_120` for driver-side JIT).

## Fast base-2 engine (v3.1: 2-Prime / 3-Prime Smart Alternating Engine)

PRPS 3.1 upgrades the v3.0 3-pass fused NTT + zero-SMEM prime-absorber engine
into a **2-Prime / 3-Prime sawtooth alternating engine** that eliminates 2-prime
length-cliff slowdowns while keeping 100% zero regression on 2-prime peak ranges:

* **Native 2-Prime & 3-Prime `< 2^30` NTT engines side-by-side**:
  * **2-Prime**: `P0 = 943,718,401` (`g = 7`), `P1 = 975,175,681` (`g = 17`),
    `inv(P0) mod P1 = 31`, `uint32_t` base-`2^g` limbs (`g ∈ [15, 25]`). All
    v3.0 2-prime kernels remain completely isolated with zero added branches or
    register pressure.
  * **3-Prime (new in v3.1)**: adds `P2 = 880,803,841` (`105 * 2^23 + 1`,
    `g = 26`, `P0*P1*P2 ≈ 2^89.39`, `inv(P0*P1) mod P2 = 293,601,411`) with
    native `uint64_t` base-`2^g` limbs (`g ∈ [30, 38]`). In 2-prime length-cliff
    ranges (e.g., `n = 2.20M`, `4.50M`, `5.52M`, `8.30M`), 3-prime cuts total
    NTT points by **25%** (e.g., `3 × 320K = 960K` vs `2 × 640K = 1,280K` at
    `n = 5.52M`) and shrinks L2 working set.
* **Zero-division 64-bit input reduction & ultra-compact 3-way Garner CRT**:
  * DIF input loads reduce 38-bit limbs to `[0, 1.61*P_m)` in 4 INT32
    instructions via 29-bit split + Shoup multiply (0 DIV, 0 CALL, 0 spill).
  * 3-way Garner CRT eliminates 60-bit modular reduction via
    `x01 ≡ a + t1 * (P0 mod P2) (mod P2)` and lazy positive differences.
  * Generalized `(k, crem)` fold split and `u128_divmod_k_shl` support
    `crem = n % g >= 32` and fold divisors `D = k << crem` up to `2^60` without
    64-bit overflow, using `longlong2` two-limb block carry pairs.
* **3-Plane Fused `DIT + CRT3 + 40-bit (lo32 + hi8)` Relaxed Absorber Fold**:
  * Runs all 3 inverse outer NTT planes in parallel in shared memory with
    strictly CTA-uniform single-PC barriers (`compute-sanitizer synccheck` 0
    errors), computes 3-way Garner CRT + 3-chunk scatter in-warp, and stores
    40-bit relaxed sums split across `r0[lo32]` + `s_hi8[hi8]` (**-58.3%**
    DIT→Fold boundary traffic), removing 100% of CRT3 and 3-tap halo from the
    fold kernel (`0` spills across all 529 `sm_120` kernels and all 3P `sm_89`
    kernels).
* **Dual-layer prime-residue absorber self-healing**:
  * First 32 and last 64 squarings run in exact 5-kernel `FastCarryMap` mode
    (zero overhead on sparse real-prime residues), backed by automatic
    mid-chain snapshot rollback and `PRPS_CERT` exact-5k self-healing.
* **`prps_v5|` hardware-adaptive startup autotuner & atomic cache**:
  * Automatically races pruned 2-prime and 3-prime layouts (`tile_log`,
    `outer_m`, `top_C`, `carry_blk`, `dit_crt_fuse`) whenever
    `3 * L3 <= 1.20 * (2 * L2)`, scaling MPS calibration streams with
    `sm_count` and `min_L` so both 24-SM laptop GPUs and 170-SM RTX 5090 cards
    select the true fastest mode per geometry bucket and cache it atomically.
  * Explicit override via `--force-primes <auto|2|3>` or `PRPS_FORCE_PRIMES=2|3`.
* **GPU-resident Shamir multi-exp certificates & cross-mode checkpoints**:
  * `PRPS_CERT` and 22-file `PRPS_PROOFNOTES` are 100% bit-exact identical
    between 2-prime and 3-prime and independently verified by `prst -proof build 512`
    and `prst -proof cert`.
  * `GSRPCK1` v1 checkpoints seamlessly interoperate between `--force-primes 2`
    and `--force-primes 3` (and PRPS 3.0).

### Measured performance (575 W RTX 5090, MPS `A→B→C→C→B→A` interleaved)

| `n` (`k`) | `PRPS 3.0` (`sq/s`, K) | `PRPS 3.1 (auto)` (`sq/s`, K) | Selected Plan | `3.1` vs `3.0` |
| --- | ---: | ---: | --- | ---: |
| `1,286,601` (`7143`) | `369,612` (17) | **`372,954`** (17) | `2P 128K t1024 df=0` | `+0.90%` |
| `1,900,002` (`9987`) | `245,869` (11) | **`246,375`** (11) | `2P 192K t4096 df=0` | `+0.21%` |
| `2,200,001` (`1005`) | `191,440` (10) | **`237,814`** (10) | **`3P 128K t4096 df=1`** | **`+24.22%`** |
| `3,420,001` (`1225`) | `145,561` (6) | **`155,194`** (9) | **`3P 192K t4096 df=1`** | **`+6.62%`** |
| `4,500,001` (`1005`) | `96,832` (5) | **`122,489`** (6) | **`3P 256K t1024 df=0`** | **`+26.50%`** |
| `5,520,152` (`1005`) | `69,702` (5) | **`93,798`** (5) | **`3P 320K t4096 df=1`** | **`+34.57%`** |
| `10,000,029` (`1005`) | `45,850` (3) | **`46,276`** (3) | `2P 1024K t4096 df=0` | `+0.93%` |

On a 24-SM RTX 4060 Laptop (`sm_89`, serial auto), 3-prime is automatically
selected at `600k (+6.3%)`, `1.90M (+5.9%)`, `2.20M (+24.9%)`, `3.42M (+3.0%)`,
`4.50M (+24.4%)`, and `5.52M (+31.6%)`, while `1.286M` and `10.0M` stay on
2-prime with zero regression.

## Build

Additional requirement compared with GPRPS: **GMP**, because PRPS serialises
proof points and certificates with GMP.

| Variable | Meaning |
| --- | --- |
| `BOOST_ROOT` | directory containing `boost/multiprecision/cpp_int.hpp` |
| `GMP_ROOT` | Windows only: directory containing `gmp.h`, `win64/libgmp-gw1.lib` and `win64/libgmp-gw1.dll` |
| `NVCC` | optional, full path to `nvcc` |

```powershell
./scripts/build-windows.ps1                 # -> build\PRPS.exe + libgmp-gw1.dll
./scripts/build-windows.ps1 -OutputDirectory out
```

```bash
./scripts/build-linux.sh                    # -> build/PRPS
./scripts/build-linux.sh /tmp/out
```

On Ubuntu the multiarch `gmp.h` lives in `/usr/include/x86_64-linux-gnu/`,
which is already on the default include path, so only `libgmp-dev` is needed.

## Usage

```
PRPS --check <k*2^n+/-1> [Fermat-witness, default 3]
PRPS --check <k> 2 <n> <c:+1|-1> [Fermat-witness, default 3]
PRPS --checkpoint-info <checkpoint-file>
PRPS --selftest
PRPS --bench-square <k> <b> <n> <c:+1|-1> <iterations>
PRPS --bench-mul <k> <b> <n> <c:+1|-1> <iterations>
```

The base is fixed at 2, so the second form accepts `2` only.

Global options:

| Option | Meaning |
| --- | --- |
| `--force-primes <auto\|2\|3>` | select 2-prime, 3-prime, or hardware-adaptive auto NTT engine (env: `PRPS_FORCE_PRIMES`) |
| `--force-ntt-blocks <1..4096>` | disable auto-tuning and force the NTT block cap |
| `--force-window-bits <1..8>` | disable automatic sliding-window selection |
| `--duty-percent <1..100>` | GPU duty cycle for a full check; default 100 |
| `--verify-cpp-int` | repeat `--check` independently with Boost cpp_int on the CPU |
| `--tuning-cache-dir <path>` | persistent NTT tuning cache (`prps_v5\|`); default `.gprps_tuning_cache` |
| `--tuning-cache-max-age-hours N` | refresh cached tuning after N hours; default 24 |
| `--no-tuning-cache` | disable the persistent tuning cache |
| `--checkpoint <path>` | save a portable SHA-256-protected check state (`GSRPCK1`, interoperable across 2P/3P) |
| `--checkpoint-every-bits <N>` | periodic save interval; 0 = end/interrupt only |
| `--resume-checkpoint` | require and resume the checkpoint file |

### Progress

A live progress bar with elapsed time and ETA:

```
progress: [#######                     ] 25.39%, bits=50782/200000, elapsed_s=11.4, eta_s=33.6
```

### Checkpoint / resume

`--checkpoint` makes a run interruptible. The checkpoint carries the processed
square count and the current residue; a companion file `«checkpoint».points`
records how much of the proof-point dump is already on disk, so a resumed run
appends the remaining points instead of starting over.

* interrupt with Ctrl+C → the current state is saved before exiting
* kill the process → at most `--checkpoint-every-bits` of work is lost
* resume with the same `--checkpoint` plus `--resume-checkpoint` (works across
  `--force-primes 2` and `--force-primes 3`)
* a completed run deletes the checkpoint automatically, after the certificate
  has been written

A resumed run produces a bit-identical residue **and** a byte-identical
certificate compared with an uninterrupted run.

## Certificates

The certificate is written to the path in `PRPS_CERT`; the proof points are
dumped to `PRPS_POINTS` and the number of points is taken from `PRPS_COUNT`
(512 matches the PrimeCrunch/proof convention). Both are environment variables
so that the format is unchanged from GPRPS.

The resulting file is byte-identical to what `prst` produces for the same
candidate, and `prst -proof cert` verifies it.

## Proof notes

Setting `PRPS_PROOFNOTES=<directory>` writes the 11 binary files (`+ 11 .md5`
sidecars = 22 files total) that `prst -proof save 512` writes, in the exact
same binary format. The directory must already exist.

| File | `type` | `index` | Value |
| --- | --- | --- | --- |
| `prst_<fp>.proof.0` | 1 | 0 | `a^k`, the first chain point |
| `prst_<fp>.proof.<count>` | 1 | `n` | the final point |
| `prst_<fp>.prod.0` … `.prod.8` | 3 | 0 … 8 | the nine level products |
| `<file>.md5` | — | — | lowercase hex MD5 of the data file |

```bash
PRPS_POINTS=pts.bin PRPS_COUNT=512 PRPS_CERT=cert PRPS_PROOFNOTES=notes \
  ./PRPS --check 1129 2 2300001 -1 3

prst "1129*2^2300001-1" -fermat a 3 -proof build 512 cert rebuilt.cert keep
prst "1129*2^2300001-1" -fermat -proof cert rebuilt.cert
```

Only the Fermat family is supported, which is what `k*2^n±1` work uses.

## Relationship to GPRPS

`PRPS/src/PRPS.cu` is a **standalone single-file translation unit** — the build
does not read, include or generate anything from `GPRPS/`.

## Verified (v3.1)

* `--selftest` passes on Windows 11 (CUDA 13.3 `sm_89`), WSL2 Linux (`sm_89`),
  and native Linux RTX 5090 (`sm_120`, CUDA 12.8), covering 2-prime, 3-prime,
  `demont_base2g_canonical_u64`, `crem >= 32`, large `k = 10^9 + 7` (`D > 2^52`),
  `df = 0 / 1`, real primes, and `F16` Layer-2 absorber rollback.
* `compute-sanitizer --tool memcheck` and `--tool synccheck`: **0 errors**
  across 3-prime `df = 0` and fused 3-plane `DIT + CRT3` (`df = 1`) for
  `G <= 3`, `G = 4`, `G = 5 / R = 5`, `G >= 5`, square, mul-cached, and Proth.
* `ptxas -v` (2,116 kernels = 529 × 4 SMs): **0 spills** across all 529 `sm_120`
  kernels on both Linux (CUDA 12.8) and Windows (CUDA 13.3), **0 spills** across
  all 529 `sm_100` kernels on Linux CUDA 12.8 (525/529 on Windows CUDA 13.3),
  and **0 spills** across all active hot kernels on `sm_86`/`sm_89` (528/529;
  only 1 unused cold shape `ntt_top_fused_dif_3p_kernel<7, 3, 8>` has 16 B stack).
* Byte-identical 512-point `PRPS_CERT` and all 22 `PRPS_PROOFNOTES` between
  2-prime and 3-prime (`9993*2^600002-1`, `prst -proof cert` & `prst -proof build 512`
  verified, `certificate RES64: 788E6EDAB24CDDE5`); full-chain 3-prime residues
  verified on RTX 5090 for `600k`, `1.286M`, `3.42M`, `5.52M`, and real primes
  `1*2^132049-1` & `1*2^756839-1`.
* Cross-mode `GSRPCK1` checkpoint resume (`2P → 3P` and `3P → 2P`) verified
  bit-exact.
