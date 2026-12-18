# GFPPS FP64 Prototype (2.5-Conv Montgomery REDC + Small-Base GFN DWT)

Standalone native IEEE-754 FP64 CUDA prototype targeting full-rate 1:2 FP64 GPUs (**Tesla P100 `sm_60`**, **Tesla V100 `sm_70`**):
- **Engine 2A (General Modular Squaring, 2.5-Conv Montgomery REDC)**: `uint4` coalesced loads, parallel Hillis-Steele block carry scan, `Tp=2` `32 KB` SMEM (`0` spills on `sm_60`/`sm_70`). On V100 (`sm_70`), `208003!/200-1` (3.37M bit) reaches **91.42 us/bit (`11.67 tasks/h` @ `6x`, 227.8 W)**, beating native `GFPPS_sm70` 4x MPS (`9.87 tasks/h`) by **+18.2%** and RTX 4060 (`~9.5 tasks/h`) by **+22.8%**, bit-exact vs GMP / `GFPPS`.
- **Engine 2B (Small-Base GFN Negacyclic DWT)**: Direct single-double base-`b` negacyclic DWT (`200000^65536+1`: **30.42 us/bit** `1x` on V100 vs `GFPS_sm70` `38.80 us/bit`, **1.28x**, bit-exact vs GMP).

## Build (CUDA 12.8)

```bash
nvcc -O3 -std=c++17 -arch=sm_70 gfpps_fp64_mont.cu -lgmp -o gfpps_fp64_sm70
```
