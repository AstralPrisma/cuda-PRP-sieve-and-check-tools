## v2026.12.25 (2026-12-25)

- **PRPS `2.9 -> 3.0` (3-Pass Fused NTT + Absorber-4k Engine + Critical Prime-Residue Absorber Self-Healing Fix)**:
  - **Core Engine & Certificate Acceleration**: Upgraded base-2 `k*2^n ± 1` engine to 3-pass fused NTT (`outer_m ∈ {1, 3, 5}`) + zero-SMEM carry-absorber fold (`absorber-4k`) + relaxed DIT+CRT fusion + GPU-resident Shamir multi-exp proof compression (`PRPS_CERT` / `PRPS_PROOFNOTES`, byte-identical to `prst -proof build 512`), `0 B` local spill across `sm_86`/`sm_89`/`sm_100`/`sm_120`; added `--threads 0` parallel multi-SM builds to `build-linux.sh` and `build-windows.ps1`.
  - **Critical Prime-Residue Absorber Fix**: On real Riesel primes `N = D*R - 1` with `(a/N) = -1` (e.g. `1225*2^1317269-1`, `a = 3`), step `n-1` hits `X_{n-1} = (D-a)*R - 1` (all `low` digits equal to `2^g - 1`), and on Proth primes `N = D*R + 1`, trailing steps hit `±R` (all-zero low digits), deterministically tripping the carry-absorber invariant. Fixed with two complementary layers:
    1. **Zero-overhead tail guard**: Last 64 squarings (`done_sq >= n - 64`) switch to exact 5-kernel `FastCarryMap` mode (`<0.001%` runtime cost), eliminating trips on all Riesel primes and `1 - 2^-63` of Proth primes.
    2. **Automatic rollback & cert self-healing**: Periodic 5% `d_safe_digits` snapshots automatically roll back (including `PRPS_POINTS` truncation) and finish in `exact-5k` if any extreme mid-chain sparse residue (e.g., Proth `j > 64` or small-order witness) ever trips; `PRPS_CERT` similarly retries in `exact-5k` automatically.
  - **Additional Fixes**: Fixed `finalize_pending_carries()` skipping `sticky_fail` check when `!pending_carries` (e.g. after final `PRPS_POINTS` emit); unified omitted CLI Fermat witness default from `2` to `3` to match `--help`; expanded `--selftest` with real absorber-scale primes (`1*2^11213-1`, `5*2^5947+1`, `3*2^2816+1`, `1*2^44497-1`) and a live Layer-2 rollback stress test (`1*2^65536+1, a=2`).
  - **Verification**: Verified `1225*2^1317269-1` (`a=3`) on Linux RTX 4090 (with `PRPS_POINTS`/`PRPS_CERT`/`PRPS_PROOFNOTES` 100% byte-identical vs `PRPS_NO_ABSORBER=1` and verified `probable prime` in `0.7s` by `prst -proof build 512`) and Windows RTX 4060 (`58.7s`, `result=PRP, res64=0000000000000001`).
- **GPRSV_K `2.7 -> 2.8` (Compact16 Pinned H2D Streaming + Steady-State Auto-Probe)**:
  - Added `Compact16` (`2 B/prime` in 128-prime chunks: 1 `uint64_t` base + 128 `uint16_t` half-offsets) pinned H2D prime batching with automatic raw fallback, cutting PCIe host-to-device prime transfer bandwidth by ~4x.
  - Added steady-state GPU BPSW vs CPU `primesieve` throughput auto-probe (`probe_gpu_bpsw_pps`, warming lazy `sqrt(p)` iterator init before timing) for optimal prime-source selection.
  - Verified `0 B` spill across all 4 SM targets (Linux static `GLIBC_2.34` + Windows CUDA 13.3) and `--selftest` 17,929/17,929 PASS on both Linux & Windows RTX 4060.
- All other 14 tools retain their verified `v2026.12.24` builds unchanged.

## v2026.12.24 (2026-12-24)

- **CSPS `1.5 -> 2.0.2` (Base-B 1.0-Conv Engine + Critical Windows Zero-GMP Newton Reciprocal Fix)**:
  - **Algorithm & Performance (`2.0`)**: Dedicated `terms=2` Base-B 1.0-Conv 5-kernel NTT engine (`catena_baseb_engine.cuh`) + `PRIMESEEKER_LAYOUT_CACHE` / MPS autotune cache (`3.00x` 1x / `9.60x` 8x MPS on RTX 5090, `2.00x-2.38x` on RTX 4060).
  - **Windows Zero-GMP Checkpoint & Resume (`2.0.1 -> 2.0.2`)**: Replaced Boost `O(N^2)` division with exact `O(M)` mod `N` + cached `O(M log M)` Barrett/REDC + divide-and-conquer Base-B conversion (`17.5s -> 0.21s` checkpoint save). Fixed a critical precision-drift bug in `fast_newton_recip` (`catena_baseb_engine.cuh`) and `pow2_mod_fast` (`fast_montgomery_core.cuh`) where doubling precision without guard bits (`next = cur * 2`) followed the divergent recurrence `C_{k+1} = C_k^2 + 1`, causing 484-bit quotient drift and an infinite hang in `while (r >= b)` when resuming large Base-B checkpoints on Windows. Fixed via `cur = 48`, rounded-up `dt60`, `next = min(target, 2*cur - 4)`, and `+8` divisor guard bits (`C_{k+1} <= C_k^2/16 + 1.008 < 2` inductively for all bit widths). Verified on 1.97M-bit `Catena(x=62033,terms=2,step=1)+1` resume (`3.97s`, bit-exact checksum parity with Linux GMP).
  - *Audit Note*: Because every caller enforces exact Euclidean post-conditions (`0 <= r < b`), the old bug could only hang (liveness) and never emit silently corrupted results.
- **CSSV `1.5 -> 2.0`**: Two-round sieve optimization with on-GPU deterministic BPSW (`cssv_gpu_bpsw.cuh`, `gfp_bpsw_gpu.cuh`).
- **GFPPS `1.7 -> 1.7.1`**: Applied the same guard-bit Newton reciprocal fix to `pow2_mod_fast` in `GFPPS/src/fast_montgomery_core.cuh` (Windows zero-GMP `delta > 128` path); `--selftest` 17/17 PASS on both Linux & Windows RTX 4060.
- All other 13 tools retain their verified `v2026.12.22` builds unchanged.

## v2026.12.22 (2026-12-22)

- **Major Tier-1 Deep-Sieve Overhaul (`PAPSV 1.4 -> 2.0`, `5.82x` on RTX 5090)**:
  - **Architecture**: Mod-3 exact bipartite split (`p == q (mod 3)`) + 1-Insert/2-Probe + 512-slot thread-contiguous `uint16_t` HT (`1 KB/thr`, 100% L2-resident on RTX 4060/4090/5090 at `B=128, BF=64 -> 12 warps/SM = 3.0 w/SMSP`) + 1-CTA-per-hit-prime 64-bit SMEM exact Pass-2 emitter (`~295x` Pass-2 speedup, `0` host FP).
  - **Math & Micro-Arch**: Exact `(k<<(n&15)) < 2^32` filter (`Q_gen: 58 -> 13`), half-width 4-`IMAD.WIDE` `d_mont62_mul_u32_add1` (zero-cost Proth `+1`), 0-reduce 1-limb `step_down_16/32/64_t1`, 15-`u64` compact Radix-8 lazy `[0,2s)` stepping, 3-stage 2-`IMAD32` lazy bijective hash (`0 IMAD.WIDE`), 8-slot register deferred HT flush (`+16.9%`), L1-cached HT loads (`+29.5%`), branchless parallel `(3,2)` Bloom (`+11.2%` + `+1.03%` ABBA), `__constant__ c[3]` broadcast (`+5.4%`), 16-bit per-half HT tags (`+1.7%`), `GFP_OPT_STAGE0_32K=1` (`+2.0%`), per-slot `slots[2].st_xfer` streams, and `sm_count * 6` tail-free BPSW scaling.
  - **Measured RTX 5090 (`sm_120`, 7-pair ABBA)**: **`3.58 M -> 20.69 M primes/s`** (static release binary **`20.83 M primes/s`**, `5.82x`, `528-559 W` / `92-97%` TDP, `87%` zero-HT ceiling; `21.26 M/s` live production after dead-Q compaction); Tier 0 (`1e9..1.2e9`) **`2.18 M -> 4.46 M primes/s`** (`2.05x`).
  - **Correctness & Tooling**: Fixed `ptxas 12.8 sm_120` warp-shattering bug in legacy Tier-0/general probe loops via uniform `__ballot_sync + __syncwarp()`, fixed BPSW partial-warp `__ballot_sync` UB and 3 inline-PTX `"=&"` constraints, added CPU-only **`--merge`** with `PARTIAL_GAP` safety & `--strict-contiguous`, accelerated `.txt` saves ~14x, and expanded `--selftest` to 7 suites (all PASS + `compute-sanitizer memcheck` & `synccheck` **0 errors**, 100% exact parity across `1e8/1e9/2p32/1e10/1e12/1e13` and `v1.4` `--resume-txt`).
- All other 15 tools (including `PAPS 1.2.1`) remain unchanged from `v2026.12.21.1`.

## v2026.12.21.1 (2026-12-21)

- **Critical Correctness Fix (`PAPS 1.2 -> 1.2.1`)**:
  - Fixed a silent carry-corruption race in `paps_engine.cuh` affecting all GPUs (`sm_86`/`sm_89`/`sm_100`/`sm_120`) whenever `t_steps >= 3` and `nb >= 2`: Decoupled Lookback allocated `kMaxDlbSlots = 16` independent `dlb_tickets[s]` counters but only 2 `dlb_tags` banks indexed by `s & 1`, causing step `s=2` to collide with step `s=0`'s same-generation tag (and `s=3` with `s=1`).
  - Expanded `dlb_tags` to `dlb_tag_banks = max(2, plan.t_steps)` across both the primary work slab and multi-stream autotune slabs, switched `launch_multistep_fold_on` to dedicated `tags + s * tag_stride`, added `1 <= t_steps <= kMaxDlbSlots` validation, and audited `dlb_resolve_cta` / `u_pong` aliasing / `load_window8_ldg` lifetimes across `t = 2..5`.
  - Hardened `--selftest` from `37/37` to **`41/41`** with forced `fold_blk=128` (`nb=6 >= 4`) multi-block `t=3` (`5*2^16384+2749*2^5800-1` `PROVED_PRIME(BLS-N+1)` x2) and `t=4 (+,+)`, `t=4 (-,-)`, `t=5 (+,+)` 256-squaring GPU vs CPU `cpp_int` bit-exact regressions.
  - Verified bit-exact across RTX 4060 `sm_89`, RTX 5090 `sm_89`, RTX 5090 `sm_120`, and `-DPAPS_OPT_DLB_RESOLVE=0` reference builds on 1.1M-digit `t=2`, `t=3`, `t=4` workloads + `compute-sanitizer --tool memcheck` **0 errors** on RTX 5090.
- All other 15 tools (including `PAPSV 1.4`) remain unchanged from `v2026.12.21`.

# 2026.12.21

- **New Prime Arithmetic Progression Toolchain (`PAPS 1.2` + `PAPSV 1.4`)**
  (100% bit-exact & byte-exact verified on RTX 4090 `sm_89` 128 SM, RTX 4060 Laptop `sm_89` 24 SM,
  and GWnum `CPU-PRP-checker` 64-bit Fermat residue cross-checks; Windows MSVC 19.51 CUDA 13.3 +
  Ubuntu 22.04 Docker CUDA 12.8 `max GLIBC 2.34`, **0 B local spill** across all kernels on
  `sm_86/sm_89/sm_100/sm_120`; all other 14 tools retain their verified `v2026.12.20` builds unchanged):
- **PAPS 1.2**: 1.0-Conv sparse trinomial IBDWT NTT engine for `k1*2^n1 ± k2*2^n2 ± 1` (and collapsed
  `k1*2^n1 ± 1`), unified 3-pass sliding-window CRT carry, `DLB=1` dynamic load balancing, lockfile-safe
  `PRIMESEEKER_LAYOUT_MODE=mps` startup autotuner, `PAPS001` SHA-256 atomic checkpoints, and built-in
  Proth/LLR/BLS deterministic prover (`--prove`). Verified **2.24x–2.47x** faster than `GFPPS 1.7`
  (2.5-Conv) on 1.11M–1.50M digit AP-3 candidates (**75.5 cands/hr** at `MPS 6x` on RTX 4090, `η = 74.8%`;
  `+24.1%` vs R0 on RTX 4060; `37/37` `--selftest` PASS; `t5k id=142810` proved in `22.7s` on 4090 / `36.4s` on 4060).
- **PAPSV 1.4**: 2-Pass zero-write warp-lockstep pairing sieve (`O(M_p + ceil(M_p/512)*M_q)` per prime)
  with 2-Word 4+4 Bloom filter and on-GPU 3-stage deterministic Baillie–PSW prime generator (`3..2^62-1`,
  `< 1%` of 1 CPU core -> zero CPU bottleneck on RTX 4090/5090). Reaches **3.87M primes/s** (`1e10`) /
  **3.68M primes/s** (`1e12`) on RTX 4090 (`19.4 min` to `1e11`, `2.85 hr` to `1e12` for 1.97M Batch-1 candidates).
  Supports `Ctrl+C` (`SIGINT`/`SIGTERM`) atomic `.txt` pause, periodic `--save-sec 300` auto-save, and
  seamless direct `.txt` `--resume` + `--pmax` extension with automatic dead `P/Q` compaction.

# 2026.12.20

- **GFP Family Full Two-Round Optimization Release (`GFPPS 1.7`, `GFPDIVSV 1.5`, `GFPPSV 1.1`)**
  (100% bit-exact & byte-exact verified on RTX 4090 `sm_89` 128 SM and RTX 4060 Laptop `sm_89` 24 SM,
  Windows MSVC 14.51 CUDA 13.3 + Ubuntu 22.04 Docker CUDA 12.8 `max GLIBC 2.34`, **0 B local spill**
  across all hot kernels on `sm_86/sm_89/sm_100/sm_120`; all other 11 tools retain their verified
  `v2026.12.19.2` builds unchanged):
- **GFPPS 1.7**: Auto-selected **Balanced-Signed 2.5-Conv** Montgomery NTT (`+1` external radix bit,
  halving FFT length on boundary workloads such as `1,000,000#+1`), hybrid `3pass` carry-fused NTT,
  5 LOO-verified SASS/PTX micro-optimizations (`MONT3`, `IMNMX`, `LAZY4P`, `STAGE2_BANK`, `SCALE_ABSORB`),
  zero-bubble 16k-bit CUDA Graph batching, and K-way startup layout autotuner wired to
  `PRIMESEEKER_LAYOUT_CACHE` / `PRIMESEEKER_LAYOUT_MODE`; RTX 4090 **1.18x-1.30x** single-lane
  (**1.30x** on `1,000,000#+1`), **1.04x-1.16x** on MPS 4x (`GFPPS001`/`GFPPS002` checkpoints 100% compatible).
- **GFPDIVSV 1.5**: On-GPU 3-stage deterministic Baillie-PSW prime generator (zero H2D prime transfer,
  `D=5` Lucas ladder + small-`q` wheel), Deferred-`R` Reverse-Horner 64-bit PTX `REDC`, `__umul64hi` `mm64`,
  branchless Stein XGCD inverse, `__constant__` limb cache + `uint4` loads, and on-GPU hit compaction
  with async CPU verify overlap; RTX 4090 **1.62x-3.16x** wall (**1.18x-1.81x** kernel), `test_auto.py`
  13/13 PASS, `.txt`/`.fac` 100% byte-exact.
- **GFPPSV 1.1**: Unified `--op div` (embeds `GFPDIVSV 1.5` core) and `--op mul` upgraded from `<2^62`
  greedy packing to Deferred-`R` Reverse-Horner 64-bit PTX `REDC` + exact-multiplicity factorial groups
  + on-GPU deterministic BPSW + Stein XGCD + production `FastP`/bitmap selftest (`2..2^62-1`);
  RTX 4090 `--op mul` **1.63x-3.79x** wall (**1.87x-27.77x** kernel, **27.77x** on `50,000!`).

# 2026.12.19.2

- **KBN Family Full Two-Round Optimization Release (`GPRPS 2.10`, `GHCWPS 2.0`, `GPRSV_K 2.7`, `GPRSV_N 1.4`, `GNCWSV 1.3.0`, `GHCWSV 1.8`) + Unified `GFPPSV 1.0`**
  (100% bit-exact & byte-exact verified on both RTX 4090 `sm_89` 128 SM and RTX 4060 Laptop `sm_89` 24 SM, Windows MSVC 14.51 CUDA 13.3 + Ubuntu 22.04 Docker CUDA 12.8 `max GLIBC 2.34`, zero hot-kernel register spills across `sm_86/sm_89/sm_100/sm_120`):
- **GPRPS 2.10** (powers `GPRPS`, `KBBPS`, `GNCWPS`): Balanced signed digit (`KBBPS` 1.0-Conv up to `b <= 1,225,514`, **7.605x** on 4090 / **3.649x** on 4060 for `1000000^1000000+1`), hybrid 3-pass NTT (`G=9,R=1,C=16` + `smallG`), K-way `PRIMESEEKER_LAYOUT_CACHE` / `MODE` autotuner; RTX 4090 **1.21x-1.98x** 1x / **1.19x-1.62x** MPS, RTX 4060 **1.15x-1.89x**.
- **GHCWPS 2.0**: New 1.0-Conv multi-limb `D = n^b * b^r` engine (`ghcwps_1conv.cuh`) with isolated `GHCW1C01` atomic checkpoints, `b=2^e` shift norm, and K-way layout autotuner; RTX 4090 **1.66x-2.62x** 1x / **2.07x-2.88x** MPS (fallback **1.19x**), RTX 4060 **1.47x-2.46x** (fallback **1.22x**).
- **GPRSV_K 2.7**: Purified pure `k*b^n +/- 1` siever (factorial/primorial moved to `GFPPSV 1.0` with migration guards), GPU 3-stage deterministic BPSW (`D=5` Lucas ladder, zero H2D), `__umul64hi` `mm64` + 3-bit window + `uint2` LUT + Newton `to_mont` + `b=2` shifted exponent; RTX 4090 **3.95x-4.61x** wall (`17.5-29.4B p/s`), RTX 4060 **1.81x-1.88x** wall.
- **GPRSV_N 1.4**: Separate 4-SM binaries, 32p/warp setup, 2-slot 16b fingerprint SMEM table, carry-safe `__umul64hi` `shoup64_lazy1` (`p < 2^62`), Mode 0 `Mont32+Shoup32`; RTX 4090 **1.66x-2.33x** kernel (**1.16x-1.34x** wall), RTX 4060 **1.10x-1.22x** wall.
- **GNCWSV 1.3.0**: Multi-mode Near `3456` lattice fusion, 5-IMAD Barrett + 2-way ILP (`846 G steps/s`), adaptive dual sparse (`shoup64` / `hot8`), v1.2.0 dual-stream crash fix; RTX 4090 **1.10x-2.99x** wall (`~5.7x` fused), RTX 4060 **1.13x-6.17x** wall.
- **GHCWSV 1.8**: GPU warp-ballot stream compaction, maximal order `b = u'v` + `R^{-(v-1)}`, `b=2` Mod-8 QR + 3-IMAD Shift-Barrett (`1.456 Tp/s`), 16-slot SMEM gap table, dynamic GPU hit buffer (fixes low-`P` large-`N` hit-overflow CPU stalls), zero Boost; RTX 4090 **1.94x-4.01x** wall (**3.18x-8.93x** GPU), RTX 4060 **2.19x-2.59x** wall.
- **GFPPSV 1.0**: Unified factorial/primorial GPU siever consolidating `GFPDIVSV` and `GPRSV_K` `!`/`#` modes (`sm_86/89/100/120`, `GLIBC <= 2.34`).

# 2026.12.19

- **P0 hotfix release for `GFNSV 1.6`** (all other 12 components retain their verified `v2026.12.18` builds unchanged):
- **GFNSV 1.6**:
  - Fixed a 64-bit intermediate-sum overflow in `shoup_lazy2_9imad` (`a1*s0 + a0*s1 >= 2^64` when `p >= 2^52` and `s4_shoup` approaches `2^64`), which dropped the `2^32` carry bit and could corrupt root chains in deep `P > 1e15` sieves (caught by `--verify` at `p = 31003553014480897, b = 278031107098, n = 17`).
  - Replaced with exact `__umul64hi(R, s4_shoup)` (tightens lazy bound to `< 2.5*p`, **0 bytes spill across `sm_86/sm_89/sm_100/sm_120`**, **2.29T roots/s** on RTX 5090 at `n=17` with 5M candidates, `--verify` 100% PASS across the entire failing `[3.014e16..3.280e16]` window).
  - Added the exact `p = 31003553014480897` regression test to `--selftest` (`19/19 PASS` on both Linux & Windows).

# 2026.12.18

- **Deep two-round Roofline/SASS/LOO optimization release for `GFPS 4.11` & `GFNSV 1.5`**
  (100% bit-exact verified on RTX 4060 Laptop `sm_89`, RTX 4090 `sm_89`, and RTX 5090 `sm_120`, zero register spills across all hot kernels; the other 11 tools retain their verified `v2026.12.17` builds unchanged):
- **GFPS 4.11**:
  - Eliminated `d_norm_centered_i64` 64-bit software-division `CALL`/`MUFU` traps via single-step `cf_norm_step1` + 4-IMAD secondary division + strict `QFits64` gating (`crt_block_carry_export_kernel<4>`: `1584 -> 544` SASS insns, `CALL=0`, `MUFU=0`, `STACK=0`).
  - Added Parallel-Plane `3pass` carry-fused NTT (`gfps_carry_fused.cuh`, 4-prime traffic `128 -> 80 B/digit`), 7 LOO-verified arithmetic/memory micro-optimizations (`MONT3`, `SCALE_ABSORB`, `LAZY4P`, `STAGE2_BANK`, `COL_TW`, `IMNMX`, dynamic `Occ3` occupancy gating), and K-way self-concurrent startup layout autotuning with atomic `PRIMESEEKER_LAYOUT_CACHE` / `PRIMESEEKER_LAYOUT_MODE` persistence.
  - Verified huge-base 1M-digit GFN-16 (`b=1.81457e15, n=16`) speedups: **1.31x–1.37x** on RTX 4060 (`23.78 us/bit` OC / `79.0 s/task`; `1.50x–1.51x` on GFN-18/19), **1.535x** on RTX 4090 `MPS 8x` (`5.04 us/bit` / `16.7 s/task`, `eta=81.3%`), **1.308x** on RTX 5090 `MPS 16x` (`3.09 us/bit` / **`10.26 s/task`**, `350.7 tasks/h`).
- **GFNSV 1.5**:
  - Fixed P0 `n=1, p ≡ 1 (mod 8)` QNR bug (`qnr=2` fail/miss) using `p ≡ 5 (mod 8)` fast-path + constexpr QR-mask search.
  - Added 3-stage compacted `prepare` (`1155`-bit wheel + SMEM presieve → MSB-first Base-2 SPRP → Proth / deterministic `< 2^64` Baillie-PSW + O(1) Newton `s4_shoup`), unified 9-IMAD lazy `R=2r` Shoup + folded coarse filter for `FastRange=false` (`b=1.81e15`), `SH24` funnel-shift for low-`P` bands (`1e12–1e13`), 2-stream async double-buffering, and `std::to_chars` buffered checkpointing.
  - Fixed `sm_100`/`sm_120` 24–28 B register spill in `sieve_roots_large` (`minBlocks=3` on `__CUDA_ARCH__ >= 1000`, 0 spill): RTX 4060 **1.82x–2.95x**, RTX 4090 **1.82x–2.81x**, RTX 5090 **`2.83x`** on `n=16` (`28.64 ms`, **2.17T roots/s**) and **`2.42x`** on `n=18` (`23.73 ms`, **2.62T roots/s**).
- **Experimental FP64 Prototype**: Added standalone native IEEE-754 FP64 2-pass IBDWT Riesel (`k*2^n - 1`) prototype under [`PRPS/fp64-proto/`](PRPS/fp64-proto/) verified bit-exact on Tesla P100 (`sm_60`) and Tesla V100 (`sm_70`).

# 2026.12.17

- **Full static-audit bug-fix & cross-GPU optimization release across all 13 public components**
  (100% bit-exact verified on RTX 4060 Laptop `sm_89` with zero 4060 regressions, plus `sm_count >= 80` RTX 4090/5090 saturation):
- **Critical bug fixes**: `CSSV 1.5` `d_mont32_mul` 64-bit carry overflow fix (`p in [2.654e9, 4.295e9]`); `GFPPS 1.6 / GHCWPS 1.7 / CSPS 1.5` chunked >10.48M-bit carry-resolve fix; `GPRPS 2.9` v2 Montgomery checkpoint isolation + `b=2^m` shape fix + `g>=22` UB fix + `--duty-percent`; `PRPS 2.9` `g>=22` UB fix; `GFPDIVSV 1.4` thread-safe `Ctrl+C` verify + full `MulMode 0/1/2` + Reverse-Horner selftest; `GPRSV_N 1.3` single-sign ABC resume & sci-notation fix; `GPRSV_K 2.6` `max_k - k` underflow fix; `GNCWSV 1.2.2` `primesieve_version()` ABI guard.
- **High-ROI speedups**: `GFPDIVSV 1.4` 6-IMUL Reverse-Horner 64-bit REDC + exact-multiplicity factorial groups (**1.73x–2.18x GPU / 3.22x wall**); `GPRSV_K 2.6` `b=2` 0-mul halving + `p > max_k` fast path (**2.17x kernel**); `GHCWSV 1.7` `q`-th power residue skip + `stride=2` 2-level gap cache (**1.60x**); `GPRSV_N 1.3` fold-`k` BSGS + canonical dual-sign probe (**1.57x**); `GFNSV 1.4` Jacobi QNR + Shoup `stride4` (**1.50x GPU**); `CSSV 1.5` MSB-first Barrett + dedicated sqr + GPU `make_mod` + SM `gy` (**1.31x**); `GNCWSV 1.2.2` L2-resident warp-indexed cold-gap table + `Fast44` dense (**+6%**, 20x less L2/VRAM); `CSPS/GFPPS/GHCWPS/GPRPS/GFPS` coalesced spectrum + 4M-limb CPU NTT + `sm_count >= 80` saturation.

# 2026.12.15

- **Full-suite optimization & audit-fix release across all 13 public components**:
  Linux binaries built on Ubuntu 22.04 + CUDA 12.8 (`max GLIBC_2.34`, static
  `cudart`/`libstdc++`/`libgcc`/`libgmp`, Driver R570+) alongside Windows CUDA 13.3
  (Driver R580+).
- **GFPS 4.9**: 4-bit pattern CUDA graphs, `batch_bits=2048`, fast `d_mul_u128_u32`,
  unrolled carry, zero-spill `__launch_bounds__` (`STACK: 0`), `2^22` CPU NTT prime fix
  (`P0=943718401, P1=998244353`). Huge-base 1M-digit GFN16 **1.35x GPU / 1.41x wall**;
  medium **1.36x**; small `b=6, n=15` **58.7x**.
- **GPRPS 2.8**: Fixed `--checkpoint` silent fallback to slow engine (**1.89x**).
- **PRPS 2.8**: Fixed Windows x64 LLP64 32-bit `unsigned long` truncation (`k >= 2^32`)
  and `b != 2` formula handling (unified 4-SM binary).
- **GFPPS 1.5 / GHCWPS 1.6 / CSPS 1.4**: `2^22` CPU NTT prime fix (`P0=943718401, P1=998244353`),
  GHCWPS duplicate `modulus()` removal (**58x** construct, **1.25x** total), GFPPS construct
  **3.3x** + standalone zero-DLL Windows exe, CSPS construct **4.3x** + GPU **1.24x**.
- **7 GPU Sievers**: `CSSV 1.4` inverse-free prefix/suffix monotone product (**6.16x / 4.30x / 1.26x**),
  `GPRSV_K 2.5` (**7.62x** kernel / **2.24x** stream), `GFNSV 1.3` (**2.17x–3.02x**),
  `GHCWSV 1.6` (**1.25x–1.38x**), `GPRSV_N 1.2` (**1.31x–1.38x**), `GFPDIVSV 1.3` (**+7%**),
  `GNCWSV 1.2.1` (2-stream default + FAST44 sparse).

# 2026.12.7

- **Unified CUDA 13 release (NVIDIA Driver R580+ required on both Windows and Linux)**:
  all 13 Linux components rebuilt on native Ubuntu 22.04 with CUDA 13.0.88
  (`GLIBC 2.34`, static `cudart`/`libstdc++`/`libgcc`, no CUDA Toolkit needed)
  alongside Windows CUDA 13.3.
- **GFPS 4.8**: 3-pass fused top-group negacyclic NTT (`G in {5..8}`, zero-conflict
  `C=32` shared memory, 1 `col_psi` load per 16 elements); RTX 5090 +2.5% to +7.1%
  single-task, +9.2% 4-way MPS GFN-18 (131,412 bits/s 4-way GFN-16); RTX 4060 +4.3%
  at GFN-18.
- **PRPS 2.7**: 3-pass fused mixed-radix top-group NTT (`R in {1,3,5}`, `G in {4..8}`)
  + `tile_log=12` for `s >= 19, m == 1`; RTX 5090 +6.7% at `n=1M` (15.90 us/sq),
  17.90 us/sq at `n=2M`, +8.9% vs CUDA 13.0 / +11.3% vs CUDA 12.8 at `n=3.5M`
  (22.69 us/sq); RTX 4060 39.43 us/sq at `n=2M`.
- **GPRPS 2.7 / GFPPS 1.4 / GHCWPS 1.5 / CSPS 1.3**: 3-pass fused mixed-radix
  top-group NTT + zero-bank-conflict `SWIZ64` & coalesced carry stores/loads;
  RTX 5090 +20.7% on GHCWPS, +11.1% on CSPS, +9.8% on GFPPS, +3.3% to +6.2% on GPRPS.
- **7 GPU sievers**: Rebuilt on Ubuntu 22.04 + CUDA 13.0.88 for unified CUDA 13
  distribution (`GFNSV 1.2`, `GHCWSV 1.5`, `GNCWSV 1.2.0`, `GPRSV_K 2.4`,
  `GPRSV_N 1.1`, `GFPDIVSV 1.2`, `CSSV 1.3`).

# 2026.12.6

- Breadth-first GPU performance release across 7 components (`GFPS 4.7`,
  `GPRPS 2.6`, `GFPPS 1.3`, `GHCWPS 1.4`, `CSPS 1.2`, `GFNSV 1.2`,
  `GHCWSV 1.5`); the remaining 6 components (`PRPS 2.5`, `GFPDIVSV 1.2`,
  `CSSV 1.3`, `GPRSV_K 2.4`, `GPRSV_N 1.1`, `GNCWSV 1.2.0`) keep their
  `v2026.12.5` binaries unchanged.
- **GFPS 4.7**: four `< 2^30` NTT primes (`998244353`, `1004535809`,
  `975175681`, `943718401`) enabling branchless lazy Montgomery/Shoup across
  all planes, 1-pass shared-memory carry (eliminating global `S128` buffers),
  DFT-merged negacyclic twist/untwist, and SM-aware outer launches
  (**1.66x-2.84x** on RTX 4060 Laptop; **1.40x-3.25x** on RTX 5090).
- **GPRPS 2.6**: fused `scale_w` witness multiply in
  `crt_mont_fold_general_kernel`, 4-bit CUDA Graph batching, automatic
  `b = 2^m -> b = 2` reduction (**1.65x-1.70x**), fix for `5793 <= b <= 16384`
  legacy fallback (**2.43x-2.84x**), and stage-minimizing `tile4096`/SM tuning
  (**1.23x-1.26x** on general `b > 2`).
- **GFPPS 1.3 / GHCWPS 1.4 / CSPS 1.2**: shared `fast_montgomery_core.cuh`
  fused single-block carry resolve/patch (with parallel fallback for large
  cyclic padding `nb > 32`), transparent 4-bit graph batching, `tile4096`, and
  SM-aware outer launches (**1.04x-1.18x** on RTX 4060 / RTX 5090).
- **GFNSV 1.2**: ordinary-domain root stepping, 4-chain ILP, and branchless
  pair-parity range filtering (**1.98x-2.20x** on RTX 4060; **2.07x-2.08x** /
  1.52 T roots/s on RTX 5090; SHA-256 identical output).
- **GHCWSV 1.5**: 2D shared-memory tiling (`tile=1024`), register gap powers,
  `n < p` fast modulo skip, `b = 2` 2-multiply fast path, and SM-scaled
  batching (**1.11x-1.59x** on RTX 4060; **1.53x-2.25x** on RTX 5090; SHA-256
  identical output).
- Reorganized top-level `README.md`, `docs/building.md`, and component READMEs
  so versions, download links, and SM matrices match the current 13-tool suite.

# 2026.12.5

- Update GFPS 4.6, GPRPS 2.5, PRPS 2.5, GFPPS 1.2, GPRSV_K 2.4, GHCWSV 1.4,
  GHCWPS 1.3, CSPS 1.1 and GFPDIVSV 1.2; GFNSV 1.1, GPRSV_N 1.1, GNCWSV 1.2.0
  and CSSV 1.3 receive the Dec 2026 banner/date refresh.
- Refresh every Windows (CUDA 13.3) and Ubuntu 22.04 / CUDA 12.8 Linux package
  for `sm_86`, `sm_89`, `sm_100` and `sm_120`.
- Fix GHCWPS `--version` to report 1.3 (the initial Dec 2026 build still printed
  1.2) and GFPPS's internal `kVersion` to 1.2 so logs agree with the banner and
  `--capabilities`.
- CudaPrimeProver 0.1.4 is released in its separate repository; it is not part
  of this suite's 13 component packages.

# 2026.12.2.2

- Rebuild every Linux executable on Ubuntu 22.04.5 with CUDA 12.8.93 so the
  packages require only GLIBC 2.34 and no CUDA Toolkit.  The CUDA runtime,
  libstdc++ and libgcc are static; PRPS also links static GMP.
- Cover CSPS, CSSV, GFPPS, GFPS, GHCWPS, GHCWSV, GFPDIVSV, GPRPS, GPRSV_K and
  GPRSV_N (four native SM targets) and PRPS 1.2 (unified four-SM fatbin).
  GPRSV_N also ships a unified four-SM fatbin.
- Refresh the ten Windows components; PRPS Windows is unchanged.  No option,
  result-format or arithmetic change is included.
- Validation on RTX 3090 (`sm_86`): 29/29 checks pass, including PRPS
  certificates and the ten tools' reference residues/survivor counts.  The ABI
  audit shows GLIBC 2.34 maximum and only `libm`/`libc` dynamic dependencies.
- Other components and the PRPS version are unchanged.

# 2026.12.2.1

- Refresh ten components with the shared fast-arithmetic work: CSPS, CSSV,
  GFPPS, GFPS, GHCWPS, GHCWSV, GFPDIVSV, GPRPS, GPRSV_K and GPRSV_N.  Component
  version numbers are unchanged; the arithmetic, setup and scheduling paths
  were replaced.
- CSPS, GFPPS and GHCWPS now share `fast_montgomery_core.cuh`: 2.5-convolution
  half-length redundant Montgomery REDC, hybrid `{1, 3, 5, 6} × 2^s` NTT with
  fused tile2048/4096 kernels, GPU Newton setup and external 15/18/21-bit
  checkpoint conversion.  The old tool-local `ntt_backend.cuh` copies are
  removed.
- GPRPS: generalise the 2-kernel Montgomery fold to arbitrary bases in
  `gprps_fast.cuh` (division-free shift path for `b = 2^k`, pre-split `uint4`
  Barrett path otherwise) and add `mul_small_witness` so a 1-bit exponent step
  needs no extra NTT.
- GFPS: add `gfps_fast_ntt.cuh`, a split-prime 3/4-prime strict `[0, P)`
  negacyclic NTT with fused outer twist, and replace the FP64 reciprocal with
  integer 128/64 Granlund-Möller division.
- CSSV: `fast44`/`2x32` Montgomery for `p <= 2^32`, a sliding `hd_term` cache
  for `terms < 8`, and a default batch of 65536.
- GHCWSV: ship the missing primesieve runtime, use `fast44`/`2x32` Montgomery,
  batch 65536 and `term_budget=16M`.
- GFPDIVSV: `fast44` when `p < 2^44 && b < 2^44`, remove the per-tile redundant
  stream synchronisation, and verify GPU hits with eight threads.
- GPRSV_N: compile-time template dispatch (`u32_mont` / `fast44` / `u64`) for
  the BSGS kernel; GPRSV_K: `fast44`/`2x32` Montgomery.
- Measured on RTX 4060 Laptop with the CPU idle: CSSV 23.27 s → 1.537 s;
  GHCWSV 21.40 s → 4.884 s; GFPDIVSV 13.38 s → 8.58 s; GPRSV_N 4.30 s →
  3.70 s; GPRSV_K 6.70 s → 6.30 s; CSPS 21.48 s → 8.64 s; GFPPS 7.52 s →
  2.65 s; GHCWPS 20.56 s → 8.56 s; GFPS 81 → 52.5 µs/bit on the GFN-16 case;
  GPRPS 156.0 s → 24.19 s for `b = 2, n = 1M`.
- Correctness: per-tool self-tests and reference residues match the previous
  binaries; Linux smoke tests pass for all ten tools; Windows and WSL2 builds
  cover `sm_86`, `sm_89`, `sm_100` and `sm_120`.
- GFNSV and GNCWSV are unchanged: neither showed a net gain, and the attempted
  edits were reverted.  PRPS 1.2 was published separately as v2026.12.2.

# 2026.12.2

- PRPS 1.2 replaces the generic exponentiation path with an engine specialised
  for `N = D*M + c` (`M = 2^(g*low)`, `D = k*2^(n mod g) < 2^32`).  A single
  folded Montgomery pass replaces CRT → 64-bit carry array → three CUB scans →
  weighted-prefix long division, keeping `0 <= X < (D+1)*M` with no conditional
  subtraction inside the loop.
- Use a hybrid `{1, 3, 5, 6} × 2^s` two-prime NTT over `P0 = 880803841` and
  `P1 = 943718401` (`inv(P0) mod P1 = 15`).  Outer stages use single-root
  Montgomery twiddles; fused shared-memory tiles use `uint2` Harvey-Shoup
  twiddles.  At n = 3.5M the transform is 393,216 points instead of 524,288.
- Build certificates and proof notes from a GPU-resident product tree, with GMP
  used only for final serialisation; certificate generation for
  `4787*2^4096-1` drops from 11.3 s to 0.8 s.  Sixty-six CUDA Graphs become nine
  power-of-two graphs, and the unused 127-entry sliding-window table is removed.
- Add a schema-2 `.gprps_tuning_cache` that records `(tile_log, outer_m)` per GPU
  and workload.  The original engine remains as the automatic fallback outside
  the fast-path envelope, or with `PRPS_FORCE_LEGACY=1`.
- Fix the `--selftest` false failures previously reported for non-base-2 cases.
- Measured on RTX 4060 Laptop including certificates: `4787*2^4096-1`
  32.3 s → 1.06 s; `7985*2^100000-1` 17.7 s → 2.99 s; `7985*2^1000000-1`
  130.5 s → 28.70 s; `2393*2^3500000-1` 961 s → 205.0 s.  These are single-host
  before/after measurements, not a cross-GPU scaling claim.
- Validation: `--selftest` passes on Windows and WSL2 Linux; for
  `4787*2^4096-1` the RES64, certificate, point dump and all 22 proof-note files
  are byte-identical to the `prst` reference; the 12-case suite, nine boundary
  cases and an interrupted checkpoint/resume run also match.
- Other tools and their binaries are unchanged.

# 2026.11.16

- Add GPRSV_N 1.1, a CUDA sieve for `k*b^n+/-1` with a fixed `k` and an exponent
  interval: a baby-step/giant-step discrete-log search per prime, independent or
  paired signs, resumable output, and optional LLR/PFGW expression export.
- Rename GPRSV to GPRSV_K (directory, source file and build output names) to make
  the direction explicit: fixed `n`, variable `k`. The program, its options and
  its 2.3 binaries are unchanged; the v2026.10.29 release assets are renamed to
  `gprsv_k-*`.
- GPRSV_N 1.1 defaults to the independent sign mode; the paired/twin mode must be
  requested with `--paired` and refuses configurations where `p=3` would remove
  every exponent (3 divides neither `k` nor the base).
- Other ten tools and their binaries are unchanged.

# 2026.10.29.1

- Add GFPDIVSV1.0 CUDA for factorial/primorial single-factor removal, dual signs, exact factor verification, atomic snapshots and offline GFPPS task conversion.
- Provide four native targets on Windows/Linux with bundled primesieve; Linux host arithmetic statically links GMP with corresponding source included.
- Other ten tools and their binaries are unchanged.

# 2026.10.29

- Add CSPS 1.0 and CSSV 1.3 for consecutive/alternate Catena Siderum power products. CSSV supports independent signs, scientific sieve bounds, periodic checked recovery and offline task conversion.
- GFPPS 1.1 accepts exact single-factor removal `n!/d±1` and `n#/q±1`, retaining legacy multiplication and GFPPS001 checkpoints. Quotient checkpoints use GFPPS002 and bind the divisor. Linux host construction optionally uses statically linked GNU GMP; Windows has native CUDA binaries with Boost host construction.
- Promote validated GPRSV_K 2.3 (then still named GPRSV) and GHCWSV 1.3 prime-generation/scheduling updates, with bundled primesieve 12.x runtime libraries. No universal speedup claim is made.
- Provide four native SM targets on both Windows and Linux for these five updated tools; distinguish CPU startup/build coverage from physical GPU testing in the manifest.
- Generic GFPS 4.5 is unchanged. Private fixed-GFN16 and recursive-Fermat tools are not part of this release.

# 2026.09.13

- GFPS4.5: remove the provably zero highest quotient digit in large-base reciprocal division; retain general input support and exact correction.
- GHCWPS1.2: checkpoint-compatible15/18/21-bit adaptive arithmetic with exact safety bounds and measured device/transform policies.
- GNCWSV1.2.0: shared multi-mode prime generation, safe per-chunk fast44 selection and sparse-workset coordinator tuning.
- Native Windows/Linux sm86/89/100/120 builds; runtime evidence is recorded separately for physically tested targets. Other components unchanged.

# 2026.09.12

- GHCWSV 1.2 adapts GNCWSV's 20%-smaller workset trigger to refresh GPU prime batches, while a separate producer batch preserves every unprocessed tail.
- Keeps the arithmetic kernel and v1/v2 snapshot formats unchanged; adds a fixed scheduling reference, recent throughput, p-boundary throughput and recent-window ETA.
- Bounded fresh-range RTX4060 Laptop measurements improve by about 4.5x including process overhead. Already sparse continuation shows no clear speedup.
- Eight native builds checked; GPU arithmetic, independent oracle comparisons, multi-launch worksets and real interrupt/resume checked on sm_89. Other seven components unchanged.

# 2026.09.11

- GHCWSV 1.1: shared-work `--sign both`, independent sign masks/factors, v2 sign-tagged snapshots, v1 compatibility, per-sign counts, and converter sign filtering.
- Windows and WSL sm_89 correctness/interrupt tests passed; all four native targets built on both platforms.
- Other seven components unchanged.

# 2026.09.10

- Add GHCWSV 1.0 and GHCWPS 1.0 for b^n*n^b±1.
- Wire user display banners with Windows UTF-8 support; sieve always prints, checker prints help/usage only.
- Add Windows/Linux native sm_86/89/100/120 artifacts and offline/network task converter.
- Other six tools and component versions unchanged.

# Changelog

## v2026.09.9 - GFPPS 1.0 parallel NTT and exact carry optimization

- Split both shared and global NTT work across the two prime planes; use
  1024-point shared tiles with 128 threads and default NTT block cap 256.
- Fuse three exact carry relaxation passes with carry-map generation, retaining
  the full CUB scan and arithmetic error checks. No bounded/truncated carry
  shortcut or unbounded carry-backtracking experiment is enabled.
- Recorded complete `2*25206!+1` checks improve throughput by 64.2% on RTX
  5090/Linux and 21.5% on RTX 4060 Laptop/Windows. Million-digit measurements
  cover prefixes only, not full completed checks.
- Keep GFPPS component version 1.0, CLI/result semantics, and `GFPPS001`
  checkpoint compatibility. Old/new residues, checkpoints, independent integer
  checks, known PRPs, and resume/error rejection cases were compared.
- Rebuild only GFPPS's eight target/platform binaries. Linux GFPPS uses an
  Ubuntu 22.04-compatible build with static C++/GCC/CUDA runtimes; glibc and
  the GPU driver remain external dependencies. See artifact build metadata.
- Reuse the other 40 binaries from v2026.09.8 with their original provenance.
  GFPS's experimental 5090 optimization is not included in this promotion.

## v2026.09.8 - GPRSV 2.1 factorial/primorial acceleration

- Replaced repeated packed-chunk remainders and Montgomery conversions with
  exact pre-seeded raw-chunk multiplication; simplified product-only REDC carry.
- Tested fixed-range RTX 4060 workloads ran about 3.3–3.5x faster, with identical
  survivors. The power-form arithmetic and sieve/resume/file interfaces remain
  unchanged. Prime 2 and small 32-bit products retain their previous path.
- Added independent integer and direct GPU inverse regression utilities;
  corrected the primorial example to use a prime endpoint.
- Rebuilt eight GPRSV binaries for Windows/Linux and four SM targets. Other
  forty executables are reused from v2026.09.7 with original build provenance.
- Sieve distribution remains in GitHub; separate PRPNet client ZIPs omit sieves.

## v2026.09.7 - GFNSV CUDA 1.1 single-file recovery

- GFNSV 1.1 writes self-contained v4 GFN/ABC/base/expression snapshots with
  bounded resume metadata, ordered survivors, and count/SHA-256 validation.
  The main file alone resumes across Windows/Linux; factor logs are optional.
- Added GPRSV-style short options, periodic survivor/progress/ETA output, and
  the combined `-4`/`-5`/`-6` efficiency limits. Efficiency-controlled runs
  override `pmax` and save their completed prefix when stopping normally.
- Legacy CUDA v3 checkpoints and validated old GFN/ABC plus v3 companion pairs
  migrate on save. Damaged v4 snapshots never fall back to an older companion.
- Both GFNSV platform packages include standard-library Python tools for
  validated offline conversion to `cand_<b>.txt`, with dry-run, per-n manifests,
  conflict checks, and safe repeat conversion. No upload or PRP testing occurs.
- Only GFNSV's eight platform/SM binaries are updated. The other 40 binaries
  are reused byte-for-byte from v2026.09.6 after source and binary hash checks;
  their prior runtime-test evidence is retained, not reported as a new test run.
- The 1.1 validation covers 47 CLI cases, compact codecs, cross-language and
  converter tests, real interruptions, and single-file cross-platform resume.
  Only `sm_89` has matching-GPU runtime evidence; other targets are cross-built.

## v2026.09.6 - Windows console UTF-8 rebuild

- All six programs initialize UTF-8 output for real Windows consoles, then
  restore the invoking console's original output codepage on normal exit.
  Input codepage is unchanged; redirected files and pipes remain UTF-8.
- Added the required local `console_utf8.hpp` helper to every component.
  Linux initialization is a no-op. Arithmetic, sieving, checkpoints, and
  component versions are unchanged.
- The exact Windows `sm_89` binaries passed 54 real-console/redirection help
  tests plus 18 complete screen-to-file comparisons. These output tests do
  not constitute another full-length PRP validation round.

## v2026.09.5 - GFPS 4.4 and GFPPS 1.0

- GFPS 4.4 fuses checked-batch carry propagation, fixed-point validation, and
  RNS export, retaining latched failures and independent adaptive replay.
  Reduced-duty, non-batched, and reference runs retain the existing path.
  CRT limits and the checkpoint format are unchanged.
- Added GFPPS 1.0 for `k*n!+/-1` and `k*n#+/-1` Fermat PRP checks, using
  exact integer NTT/Montgomery arithmetic without GPU FP64.
- GFPPS supports explicit SHA-256 checkpoints, Windows/Linux cross-resume,
  safe Ctrl+C handling, and default 100,000-bit progress. There is no implicit
  checkpoint file, PRPNet integration, or deterministic proof generation.
- Build, smoke, and release packaging scripts now cover six tools and all
  source/header hashes. GPRPS 2.3, GFNSV 1.0, GPRSV 2.0, and GNCWSV 1.0
  retain their component versions.
- Published validation distinguishes complete PRP checks from million-digit
  GFPPS prefix timing extrapolations and cross-compiled GPU architectures.

## v2026.09.4 - GFPS 4.1, GPRPS 2.3, and GFNSV CUDA 1.0

- GFPS 4.1 enables half-length negacyclic NTT, DIF/DIT and shared-memory kernel
  fusion, plus checked carry batches with whole-batch adaptive replay.
  `--reference-mode`, `--batch-bits`, and diagnostic replay controls support
  direct result comparisons. Windows duty throttling now waits after short
  work windows instead of rounding a delay after every square.
- GPRPS 2.3 enables condition-checked weighted division scans and compact carry
  reduction, preserving exact fallback behavior for other arithmetic shapes.
- Added GFNSV CUDA 1.0 for generalized Fermat interval sieving, with paired-root
  enumeration, default CPU factor verification, and saved-state continuation.
  The separate CPU GFNSV archive is not part of this repository.
- The local source tree, build matrix, component documentation, smoke tests,
  and packaging configuration now cover five tools.
- Added the exact GFPS even-base CRT ceilings for n=10..20; larger n is marked
  `Not supported`. Approximate `--analyze` output is not authoritative at the boundary.
- Release packaging validates explicit compiler, flags, source/header hashes,
  binary hashes and runtime-test evidence instead of inferring tests from SM names.

## 2026-09-04 - Cross-platform interrupt and live-output fix

- Updated the toolkit's matching Python clients so each child has an isolated
  process group/session and interrupt delivery flows once from outer client to
  wrapper to CUDA checker. Repeated interrupts are ignored during shutdown so
  cleanup and final output draining can finish.
- Replaced blocking Windows pipe reads in those clients with background
  readers, keeping the main thread responsive to `Ctrl+C`/`CTRL_BREAK`.
- GFPS now saves the latest safe main checkpoint when interrupted and exits
  with status 130; interrupted tasks remain available for resume and are not
  submitted or released as completed.
- GFPS and GPRPS now flush redirected output in real time on Windows. This fixes
  delayed GPRPS progress/checkpoint output and makes GFPS interruption visible
  throughout the three-layer client process tree.

## 2026-09-04 - GPRPS arithmetic checkpoints

- Added portable, SHA-256-protected `GSRPCK1` checkpoints for CUDA `--check`
  runs, including periodic saves, completion saves, checkpoint inspection, and
  strict resume validation.
- Added safe `Ctrl+C`/`CTRL_BREAK` handling. Long zero-bit runs are split into
  at most 64-square chunks so an interrupt can synchronize and save promptly.
- Checkpoints contain only canonical radix limbs and progress metadata; NTT
  tables, tuning data, and CUDA Graphs are rebuilt on resume.
- Validated Windows/Linux cross-resume, completed-state replay, known PRP and
  composite results, corrupted-file rejection, and real process-tree interrupts.

## 2026-09-04 - Windows GFPS checkpoint fix

- Fixed periodic GFPS checkpoint updates on Windows. The Microsoft C runtime
  `rename()` does not replace an existing destination, so the second save used
  to stop a run with `cannot move checkpoint temp file into place`.
- Windows now flushes the completed temporary checkpoint and atomically replaces
  the previous file with `MoveFileExW`.
- Revalidated fresh writes, repeated overwrites, restart/resume, SHA-256 parsing,
  and the GFPS CUDA self-test on `sm_89`.

## 2026-09-03 - Initial public source release

- GFPS 4.0: CUDA probable-prime testing for generalized Fermat numbers.
- GPRPS 2.0: CUDA probable-prime testing for generalized Proth/Riesel forms.
- GPRSV 2.0: CUDA sieve for generalized Proth/Riesel, primorial, and factorial forms.
- GNCWSV 1.0: CUDA sieve for generalized Cullen/Woodall and near Cullen/Woodall forms.
- Added reproducible Linux/WSL and Windows build scripts for `sm_86`, `sm_89`,
  `sm_100`, and `sm_120`.
- Added MSVC portability for host-side 128-bit arithmetic and Windows SDK macro
  compatibility without changing CUDA kernels.

This is the first release of the four tools in a single source repository. Each
tool keeps its own program version; repository release tags use calendar dates.
