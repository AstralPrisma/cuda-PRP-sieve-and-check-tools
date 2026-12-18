# PRPS FP64 Riesel Prototype (`N = k * 2^n - 1`)

Standalone native IEEE-754 FP64 CUDA IBDWT prototype for Riesel (`k * 2^n - 1`) probable-prime testing, targeting full-rate 1:2 FP64 GPUs such as **NVIDIA Tesla P100 (`sm_60`)** and **Tesla V100 (`sm_70`)** (and extensible to A100/A30 `sm_80` / H100 `sm_90`).

## Architecture Highlights

- **True 2-kernel squaring loop** (`carryFused` + `tailSquare`, zero separate carry pass, zero global `carryOut` HBM2 round-trip, zero cooperative `grid.sync()`): boundary carry is fused directly into the row FFT epilogue (`DeltaU0`/`DeltaU1`).
- **Algebraic real-split squaring identity** in `tailSquare` (eliminates `cmul_conj` and `tw2Nc`, `-28%` FP64 ops, `~44-52%` `DFMA`), `Tp=2` (`32 KB` SMEM, 2 blocks/SM) for barrier latency hiding and L1 retention on both Pascal and Volta.
- **Zero-spill, zero-`MUFU` pure-FP64 rounding/carry** (`RND_BIG = 1.5 * 2^52`, hoisted exact FP64 reciprocals, 4-bit row-major weight/adj masks): `0 bytes stack frame`, `MUFU=0`, `LDL/STL=0` across all hot kernels on both `sm_60` and `sm_70`.
- **Volta ITS verified & 100% bit-exact**: matches `kite` (`sm_60` / `sm_70`) bit-for-bit on full PRP runs (`2393*2^90001-1`, `2393*2^1000000-1`, `2393*2^1927265-1`) and multi-shape `3.5M` / `6.644M` prefix runs.

## Build (CUDA 12.8; note CUDA 13.0+ dropped `sm_60`/`sm_70`)

```bash
# Tesla P100 (sm_60)
nvcc -O3 -std=c++17 -arch=sm_60 prps_fp64_riesel.cu -o prps_fp64_sm60

# Tesla V100 (sm_70)
nvcc -O3 -std=c++17 -arch=sm_70 prps_fp64_riesel.cu -o prps_fp64_sm70
```

## Measured Riesel (`2393 * 2^n - 1`) Throughput vs `kite` CUDA (INT32 NTT)

| Target | Tesla P100-SXM2-16GB (`sm_60`, 1480 MHz) | Tesla V100-SXM2-16GB (`sm_70`) |
| --- | --- | --- |
| `1M` (`L=73,728`) | **70,472 sq/s** (`14.19 us/sq`, `6x`, **2.41x** vs `kite`, `175 W`) | **108,460 sq/s** (`9.22 us/sq`, `8x`, **2.77x** vs `kite`, `243 W`) |
| `1.93M` (`L=163,840`) | **39,777 sq/s** (`25.14 us/sq`, `6x`, **2.24x** vs `kite`, `212 W`) | **59,092 sq/s** (`16.92 us/sq`, `8x`, **1.63x** vs `kite`, `253 W`) |
| `3.5M` (`L=262,144`) | **31,651 sq/s** (`31.59 us/sq`, `4x`, **3.56x** vs `kite`, `222 W`) | **45,063 sq/s** (`22.19 us/sq`, `6x`, **1.84x** vs `kite`, `1530 MHz`) |
| `6.644M` (`L=524,288`) | **17,754 sq/s** (`56.33 us/sq`, `4x`, **3.62x** vs `kite`, `246 W`, `3.92x` perf/W) | **23,880 sq/s** (`41.88 us/sq`, `6x` @ 1530 MHz, **1.92x** vs `kite`)<br>**20,288 sq/s** (`49.29 us/sq`, `6x` @ 1312 MHz, **153.6 W / 132.1 sq/s/W**) |

> Note: This is a research/benchmark prototype without checkpoint persistence yet; production integration requires adding checkpoint save/resume and periodic Gerbicz error verification.
