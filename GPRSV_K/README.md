# GPRSV_K 2.7 CUDA

Generalized Proth/Riesel Siever dedicated to **`k*b^n +/- 1`** (fixed `n`, sieving a `k` interval).

> **What's New in v2.6**:
> - **On-GPU 3-stage deterministic BPSW prime generator (`--prime-generator gpu`, auto-selected in `auto` mode for large GPU spans)**: Wheel-1155 + SMEM bitmap presieve (`q <= 8191`) -> Base-2 SPRP -> split `D=5` branchless Montgomery Lucas Ladder / general Strong Lucas Selfridge (proven 100% deterministic for all `p < 2^64`), eliminating CPU prime generation and PCIe H2D bottlenecks.
> - **Zero-CALL, zero-spill 62-bit PTX Montgomery & shifted-exponent `b=2` arithmetic**: Unified overflow-free `fast62_ptx` mul/sqr/red across `p <= 2^62 - 1`, 3-bit constant-memory sliding window for uniform `n`, `uint2{s, tail}` reciprocal LUT + exact `udiv64_const_62` magic division, Newton-Barrett `to_mont` eliminating `c.r2`, and shifted-exponent `d = n + 64` `b=2` halving saving 5–6 squarings per prime.
> - **Host safety & reliability**: Atomic file writes (`fsync` + `rename` on POSIX; `FlushFileBuffers` + `MoveFileExW(..., MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)` with retry on Windows), `--engine-info`, clean `--version`, fast regex-free input/factor parsing, and expanded `--selftest` covering `p > 3e16` through `2^62 - 1`.
> - **Migration Notice (v2.5+)**: Factorial (`k*n! +/- 1`) and primorial (`k*n# +/- 1`) sieving has been separated from `GPRSV_K` and consolidated with `GFPDIVSV` into the unified **`GFPPSV`** tool (`--op mul`). Passing `-t 2`, `-t 3`, `--family`, `!`, `#`, or factorial/primorial `ABC`/`ABCD` files to `GPRSV_K` prints a clear migration error directing you to `GFPPSV` and exits non-zero.
>
> 中文：`GPRSV_K` 2.5 起净化为纯 `k*b^n ± 1` 专用 GPU 筛子；原阶乘（`k*n! ± 1`）与素数阶乘（`k*n# ± 1`）筛分已完整迁移至统一工具 **`GFPPSV`**（`--op mul`）。

## Supported Forms

```text
k*b^n - 1        k*b^n + 1
```

- Default **twin mode**: `-1` and `+1` for a given `k` are sieved as a pair (`ABCD`, `ABC`, or `NewPGen`).
- **Independent mode** (`-s` / `--independent`): `-1` and `+1` are retained and sieved separately (`ABC`).
- Optimized `b=2` Proth/Riesel zero-mul halving path and `p > max_k` zero-division fast path are preserved unchanged.

## Quick Start

```sh
# Twin general-base sieve (ABCD output)
./GPRSV_K_sm_89 -k 2 -K 100000 -b 799 -n 325799 -t 1 -P 1e9 -f D -o k_b799.pfgw -O k_b799.factors --verify

# Independent b=2 Proth/Riesel sieve (ABC output)
./GPRSV_K_sm_89 -k 1 -K 100000 -b 2 -n 10000 -s -f A -P 1e9 -o k_b2_ind.pfgw --verify

# Resume from ABC / ABCD / NewPGen file
./GPRSV_K_sm_89 -i k_b799.pfgw -P 2e9 -o k_b799_p2.pfgw --verify

# Built-in GPU arithmetic selftest (b=2 tiers 0/1/2 + general bases across 32/44/62-bit primes)
./GPRSV_K_sm_89 --selftest
```

## Building

Linux (Ubuntu 22.04 `primes-jammy-cuda128` static `libstdc++`/`libgcc`/`cudart`, max `GLIBC_2.34`):

```sh
./scripts/build-linux.sh build sm_86 sm_89 sm_100 sm_120
```

Windows (CUDA 13.3 + MSVC):

```powershell
.\scripts\build-windows.ps1 -OutputDirectory Windows sm_86 sm_89 sm_100 sm_120
```

## License

Derived from GPL-2.0-or-later mtsieve `twinsieve` (`Copyright (C) Mark Rodenkirch, 2018`).
Distributed under the GNU General Public License, version 2 or later.
