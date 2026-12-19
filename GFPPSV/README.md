# GFPPSV 1.1 CUDA

Version 1.1 upgrades both unified modes (`--op div` and `--op mul`) with two-round
Roofline/SASS/LOO optimizations: **on-GPU 3-stage deterministic Baillie-PSW** prime
generation (zero H2D prime transfer), **Deferred-`R` Reverse-Horner 64-bit PTX REDC**
with exact-multiplicity factorial grouping (replacing legacy `<2^62` greedy packing in
`--op mul` for up to **27.8x** kernel / **3.79x** wall speedup on RTX 4090), branchless
Stein XGCD inverse, `__constant__` limb cache + 128-bit `uint4` loads, on-GPU hit
compaction, and async CPU verification (**1.62x-3.79x** wall speedup across `div` and
`mul`, **0 B local spill** across `sm_86/sm_89/sm_100/sm_120`, 100% compatible with
`GFPDIVSV 1` and `ABC`/`ABCD` formats).

Unified **Generalized Factorial / Primorial Prime Siever** consolidating:

- **`--op div`** (formerly `GFPDIVSV`): factor-removal sieving for `n!/d +/- 1` and `n#/q +/- 1`;
- **`--op mul`** (migrated from `GPRSV_K`): multiplier sieving for `k*n! +/- 1` and `k*n# +/- 1`.

Survivors are candidates, **not primality proofs**; use `GFPPS` for subsequent PRP checks.
For `k*b^n +/- 1` sieving, use `GPRSV_K` (now dedicated solely to `k*b^n +/- 1`).

> 中文：GFPPSV 统一承担阶乘/素数阶乘的全部 GPU 筛分：`--op div` 承接原 `GFPDIVSV`（`n!/d ± 1`、`n#/q ± 1`），`--op mul` 承接原 `GPRSV_K` 剥离出的 `k*n! ± 1`、`k*n# ± 1` 路径；两者也可由命令行参数或 `-i` 文件头自动识别，100% 兼容旧格式与续筛。

## Mode Selection

Specify `--op div` or `--op mul` explicitly, or omit `--op` to auto-detect:

- **`div` auto-detection**: `--family` / `--sign` (without `mul` flags), `--divisor-min/max`, `--verify-cuda`, `--gpu-product`, `--gpu-chains`, `--stop-file`, or `-i` file starting with `GFPDIVSV 1`.
- **`mul` auto-detection**: `-k/--kmin`, `-K/--kmax`, `-t/--termtype 2|3`, `-n/--exp`, `-s/--independent`, `-f/--format A|D`, `-p/--pmin`, `-I/--inputfactors`, `--verify`, `--prime-generator`, `--max-factor-seconds`, or `-i` file starting with `ABC`/`ABCD` containing `!` or `#`.
- Passing `k*b^n +/- 1` flags (`-b/--base`, `-t 1`, `-r/--remove`, `-f N`) or a `b^n` / NewPGen file emits a clear error pointing to `GPRSV_K`.

## Quick Start

### `div` mode (`n!/d +/- 1`, `n#/q +/- 1`)

```sh
# New factorial / primorial divisor-removal searches
./bin/linux-x64/GFPPSV_sm_89 --op div --n 26951 --family factorial --sign both -P 1e9 -o div_26951_both.txt
./bin/linux-x64/GFPPSV_sm_89 --op div --n 100003 --family primorial --sign both -P 1e9 -o div_100003_both.txt

# Resume (auto-detects div mode from GFPDIVSV 1 header; 100% compatible with old GFPDIVSV snapshots)
./bin/linux-x64/GFPPSV_sm_89 -i div_26951_both.txt -P 2e9
```

### `mul` mode (`k*n! +/- 1`, `k*n# +/- 1`)

```sh
# Twin factorial sieve (ABCD output, 100% compatible with legacy GPRSV_K -t 3)
./bin/linux-x64/GFPPSV_sm_89 --op mul -k 1 -K 10000 -n 500 -t 3 -P 1e9 -o twin_500f.pfgw -O f500.factors --verify

# Independent (+1 / -1) primorial sieve (ABC output, legacy GPRSV_K -t 2 -s)
./bin/linux-x64/GFPPSV_sm_89 -k 1 -K 10000 -n 1009 -t 2 -s -f A -P 1e9 -o ind_1009p.pfgw --verify

# Single-sign convenience generation in mul mode
./bin/linux-x64/GFPPSV_sm_89 --op mul -k 1 -K 10000 -n 500 -t 3 --sign + -P 1e9 -o plus_500f.pfgw

# Resume any legacy GPRSV_K factorial/primorial ABC or ABCD file (auto-detected)
./bin/linux-x64/GFPPSV_sm_89 -i twin_500f.pfgw -P 2e9 -o twin_500f_p2.pfgw
```

On Windows, use `bin\windows-x64\GFPPSV_sm_89.exe` (keep `primesieve.dll` beside the executable or in `lib\`).

## Diagnostics & Selftests

```sh
./GFPPSV_sm_89 --selftest           # runs both div (Reverse-Horner/legacy) and mul CUDA selftests
./GFPPSV_sm_89 --op div --selftest  # div CUDA arithmetic selftest only
./GFPPSV_sm_89 --op mul --selftest  # mul product-inverse CUDA selftest only
./GFPPSV_sm_89 --selftest-primes    # div prime stream selftest
./GFPPSV_sm_89 --selftest-supplier  # div adaptive supplier hysteresis selftest
./GFPPSV_sm_89 --op div --help      # full div-mode option reference
./GFPPSV_sm_89 --op mul --help      # full mul-mode option reference
```

## Module Layout

```text
GFPPSV/
├── src/
│   ├── GFPPSV.cu                  Unified entry, signal handling, CLI/header auto-dispatcher
│   ├── gfppsv_common.hpp          Shared version metadata and lock-free stop state
│   ├── gfppsv_div.cuh / .cu       div mode (GFPDIVSV 1 snapshot, cancellation, adaptive prime supply)
│   ├── gfppsv_mul.cuh / .cu       mul mode (ABC/ABCD, pinned prime pipeline, isolated product-inverse backend)
│   ├── cuda_backend.hpp / .cu     Reverse-Horner 64-bit REDC + legacy modular product GPU backend
│   ├── factorial_expression.hpp   Exact factorial/primorial model shared with GFPPS
│   ├── primesieve_iterator.h      primesieve 12.x C iterator ABI header
│   ├── sha256.hpp                 Self-contained SHA-256 implementation
│   └── console_utf8.hpp           Windows UTF-8 console output guard
└── scripts/
    ├── build-windows.ps1 / .bat   Windows CUDA 13.3 + MSVC + Boost 1.83 build (sm_86/89/100/120)
    ├── build-linux.sh             Linux Ubuntu 22.04 CUDA 12.8 static build (sm_86/89/100/120)
    ├── candidates.py              Checked GFPDIVSV 1 snapshot reader/exporter (div mode)
    ├── gfpdivsv_to_tasks.py       div-mode snapshot -> canonical Prime Seeker GFPPS tasks
    └── gfppsv_mul_to_tasks.py     mul-mode ABC/ABCD -> GFPPS expressions or canonical tasks
```

## Offline Task Conversion

```sh
# div-mode snapshots (GFPDIVSV 1 format)
python scripts/candidates.py div_26951_both.txt --expressions div_exprs.txt
python scripts/gfpdivsv_to_tasks.py div_26951_both.txt --out-dir div_tasks

# mul-mode survivor files (ABC/ABCD format)
python scripts/gfppsv_mul_to_tasks.py twin_500f.pfgw --expressions mul_exprs.txt
python scripts/gfppsv_mul_to_tasks.py twin_500f.pfgw --out-dir mul_tasks
```

## Building

Linux (inside Ubuntu 22.04 `primes-jammy-cuda128` container, static `libstdc++`/`libgcc`/`cudart`, optional static `GMP_ROOT`):

```sh
GMP_ROOT=/path/to/gmp-6.3.0-jammy-static ./scripts/build-linux.sh bin/linux-x64 sm_86 sm_89 sm_100 sm_120
```

Windows (PowerShell with CUDA 13.3 + MSVC + Boost 1.83 headers):

```powershell
$env:BOOST_ROOT = "D:\BY\primes\Tools\BuildDependencies\boost_1_83_headers"
.\scripts\build-windows.ps1 -OutputDirectory bin\windows-x64 sm_86 sm_89 sm_100 sm_120
```

## Runtime Libraries & License

Optional `primesieve` 12.x (`primesieve.dll` on Windows, `libprimesieve.so.12` on Linux) is loaded dynamically from the executable directory, `lib/`, system paths, `--primesieve-library`, or `GFPPSV_PRIMESIEVE_LIBRARY` (with fallback `GFPDIVSV_PRIMESIEVE_LIBRARY`). Keep `COPYING.primesieve` alongside the shared library.

Distributed under the GNU General Public License, version 2 or later (`GPL-2.0-or-later`). See [`LICENSE`](LICENSE).
