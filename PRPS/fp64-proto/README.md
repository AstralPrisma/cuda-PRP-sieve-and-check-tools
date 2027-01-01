# PRPS FP64 Riesel Engine v3.3 (`N = k * 2^n - 1`)

Standalone, zero-dependency (no GMP/Boost) native IEEE-754 FP64 CUDA IBDWT production engine for Riesel (`k * 2^n - 1`) probable-prime testing, targeting full-rate 1:2 FP64 GPUs such as **NVIDIA Tesla V100 (`sm_70`)**, **Tesla P100 (`sm_60`)**, and extensible to A100/A30 (`sm_80`) / H100 (`sm_90`).

## Architecture & Production Features (v3.3)

- **True 2-kernel squaring loop (`carryFused` + `tailSquare`)**: zero separate carry pass, zero global `carryOut` HBM2 round-trip, zero `grid.sync()`. Boundary carry is fused into row FFT epilogues (`DeltaU0`/`DeltaU1`).
- **Round-2 V100 (`sm_70`) microarchitecture tuning & 26-shape Pareto frontier**:
  - Direct-global slab pointers (`100% STG.E.128`, `0/0` register spill across all 109 kernels, `MUFU=0`, `CALL=0` across all hot kernels).
  - Real-split v3 (`REAL_SPLIT_V3=1`), 3-step geometric twiddle reset (`TW_MODE=1`), Volta zero-branch FMA error tracking (`FAST_ERR=1`), column-bank SMEM swizzle (`SWZ_COL=1`), and per-kernel Volta carveouts (`96 KB` SMEM for `>21 KB` mixed-radix kernels, driver default for `<=21 KB`).
  - **22 active Pareto-optimal FFT shapes (`8K` to `1024K`, 26 total via `--force-L`)**: empirically pruned all 4 strictly dominated heavy-radix shapes (`73,728` → `81,920` `+19.9%`, `147,456` → `163,840` `+13.7%`, `294,912` → `327,680` `+15.4%`, `491,520` → `524,288` `+7.4%–21.3%`) plus Good-Thomas 3-factor PFA (`368,640 = 2 * 45 * 8 * 512`), intermediate `H=64` shapes (`8K..64K`), and exact small-`n` CPU fallback for complete `n >= 2` to `14.4M+` coverage.
  - **Zero-Spin Host Synchronization (`cudaDeviceScheduleBlockingSync` + `cudaEventBlockingSync`)**: eliminates CUDA busy-wait CPU burn (reduces host CPU usage from ~1,200% under 6-way MPS to `< 50%` single-process, freeing cores for CPU workers; opt-out via `PRPS_SPIN_SYNC=1`).
  - **Heterogeneous Lockstep Batching + Per-Slot 512-pt Proof Export (`--batch-check` + `--batch-proof-dir`)**: packs `K` independent Riesel candidates `(k_i, n_i, witness_i, [proof_dir_i])` in one 2-kernel grid launch with `top_t in {L, L-1, L-2}` coexistence, sharded multi-thread pinned async D2H point collection, multi-stream GPU-resident `k<=4` Shamir cert + 22-file `notes/` generation, and structured `prps-batch-slot:` stdout output—completely replacing external NVIDIA MPS.
  - **Auto Batch Planner (`--plan-batch <k> <n>`)**: lightweight read-only subcommand reusing `select_shape()` to emit exact `(L, W, H, recommended_K, auto_B, min_n_same_L, max_n_same_L)` JSON calibrated for V100 12GB (and scaled by VRAM/SM count).
- **Full `PRPS 3.0` CLI & Proof Protocol**:
  - `--check <k*2^n-1> [witness]`, `--check <k> 2 <n> -1 [witness]`, `--batch-check <expr1,expr2,...|@listfile>`, `--plan-batch <k> <n>`, `--batch-proof-dir <dir>`, `--batch-proof-count <512>`, `--checkpoint`, `--checkpoint-every-bits`, `--resume-checkpoint`, `--checkpoint-info`, `--selftest`, `--bench-square`, `--bench-mul`, `--duty-percent`, `--engine-info`.
  - **SHA-256 atomic checkpoints**: single-candidate `GSRPCK1` v1 (wire-compatible with `PRPS 3.0` + `.points` companion) and heterogeneous batch `FP64BCK1` v1 + `PRPSBPTS1` per-slot `.points` companion (`tmp + fsync + rename + dir fsync`, graceful `SIGINT` exit `130`, byte-identical cert & notes across resume).
  - **Gerbicz-Li verification & automatic rollback**: GPU FP64 modular multiplication (`tailCacheCol` + `tailMulCached`, `0/0` spill, `~1.12x` squaring cost) verifies `d^(2^L) * x_base == x_blk * d` periodically, at `SIGINT`, and at chain end (`< 0.7%` overhead).
  - **Automatic FFT upshift safety net (`max_err >= 0.38`)**: distinguishes transient single-shot glitches from deterministic roundoff overflow, rolls back to the last verified safe residue, upshifts to the next valid FFT shape in `kShapes`, and resumes seamlessly (truncating per-slot `pts.bin` cleanly).
  - **`prst`-compatible proof export**: async double/ring-buffered `PRPS_POINTS` (`PRPSPTS1`), GPU-resident `k<=4` Shamir multi-exp + 3-bit sliding-window `PRPS_CERT` (CUDA-Graph accelerated), and 22-file `PRPS_PROOFNOTES` verified byte-identical to `prst -proof build 512` and `prst -proof cert`.

## Build (CUDA 12.8; note CUDA 13.0+ dropped `sm_60`/`sm_70`)

```bash
# Tesla V100 (sm_70, static cudart, zero external GMP/Boost dependency)
nvcc -O3 -std=c++17 -arch=sm_70 --cudart static prps_fp64_riesel.cu -o prps_fp64_sm70

# Tesla P100 (sm_60)
nvcc -O3 -std=c++17 -arch=sm_60 --cudart static prps_fp64_riesel.cu -o prps_fp64_sm60
```

## Usage Examples

```bash
# Self-test (tailMulCached 8K..1024K, Gerbicz-Li fault-injection rollback, max_err>=0.38 upshift, SHA-256 single & batch checkpoints)
./prps_fp64_sm70 --selftest

# Single Riesel check with PRPS_POINTS, PRPS_CERT, PRPS_PROOFNOTES & atomic SHA-256 checkpoint
mkdir -p notes
PRPS_POINTS=pts.bin PRPS_COUNT=512 PRPS_CERT=out.cert PRPS_PROOFNOTES=notes \
  ./prps_fp64_sm70 --check "1225*2^1317269-1" 3 --checkpoint run.ckpt --checkpoint-every-bits 200000

# Verify proof notes & certificate with prst
(cd notes && prst "1225*2^1317269-1" -fermat a 3 -proof build 512 cert rebuilt.cert keep \
          && prst "1225*2^1317269-1" -fermat -proof cert rebuilt.cert)

# Heterogeneous Lockstep Batching with Per-Slot 512-pt Proof Export & SHA-256 Atomic Checkpoint
./prps_fp64_sm70 --batch-check "2393*2^3500000-1,1225*2^3500005-1,1225*2^3500009-1" \
  --batch-proof-dir ./batch_proofs --batch-proof-count 512 --checkpoint batch.bckpt
./prps_fp64_sm70 --checkpoint-info batch.bckpt
./prps_fp64_sm70 --batch-check --checkpoint batch.bckpt --resume-checkpoint

# Auto batch planner (returns exact L, recommended K*, auto_B, and [min_n_same_L, max_n_same_L])
./prps_fp64_sm70 --plan-batch 1111 2014607
```

## Measured Throughput on Tesla V100-PCIE-12GB (`sm_70`, 1380 MHz, 3072-bit HBM2)

Kernel-loop timings measured with every-step error tracking (`TrackErr=1`), 7-pair interleaved `A→B→B→A` on V100-PCIE-12GB, plus live end-to-end production throughput (`--batch-size auto`, `BlockingSync`, Gerbicz-Li + 512-pt GPU Shamir proof + atomic checkpoint):

| Target (`N = k*2^n - 1`) | FFT Shape (`L`) | Baseline v2 (MPS) | Production v3.3 (Lockstep Batch) | Speedup | Throughput |
| --- | --- | --- | --- | --- | --- |
| `1.00M` (`2393*2^1000000-1`) | `81,920` (`5×32×256`, skips `72K`) | `10.77 µs/sq` | **`7.77 µs/sq`** (`K*=32`) | **`1.386×`** | `128,700 sq/s` |
| `1.93M` (`2393*2^1927265-1`) | `163,840` (`5×64×256`, skips `144K`) | `19.14 µs/sq` | **`12.73 µs/sq`** (`K*=32`) | **`1.504×`** | `78,555 sq/s` (`29.95–30.8 s/cand` end-to-end @ `2.15M–2.22M`, `117–120 cand/hr`) |
| `3.50M` (`1225*2^3500000-1`) | `262,144` (`256×512`) | `27.16 µs/sq` | **`23.68 µs/sq`** (`K*=32, B=15`) | **`1.147×`** | `42,230 sq/s` |
| `4.20M` (`1111*2^4200000-1`) | `327,680` (`5×64×512`, skips `288K`) | — | **`23.89 µs/sq`** (`K*=40, B=6`) | **`+15.4%`** vs `288K` | `41,859 sq/s` (`439 GB/s`) |
| `5.00M` (`1225*2^5000000-1`) | `368,640` (`45×8×512`) | `54.57 µs/sq` | **`30.27 µs/sq`** (`K*=40, B=6`) | **`1.803×`** | `33,036 sq/s` |
| `6.644M` (`2393*2^6644000-1`) | `524,288` (`512×512`, skips `480K`) | `53.44 µs/sq` | **`38.67 µs/sq`** (`K*=40, B=6`) | **`1.382×`** | `25,860 sq/s` (`434 GB/s`, `~89%` Roofline) |

> **Auto-planner (`--plan-batch`) V100 12GB Pareto defaults** (0-tail-wave SM-aligned, avoiding the `H=512, K=32/B=8` cliff): `L <= 64K → K*=40 (B=12)`, `80K..160K → K*=32 (B=15)`, `192K..224K → K*=40 (B=6)`, `256K → K*=32 (B=15)`, `320K..512K → K*=40 (B=6)`, `576K..768K → K*=24 (B=10)`, `1024K → K*=16 (B=15)`. Live production on EPYC + V100-PCIE-12GB (`k=1111, n≈2.15M–2.22M`, `L=163,840`, `K*=32`, no MPS) achieves **`~30.6 s/cand` (`~117.6 cand/hr`)** at **`~19%` host CPU** (`~57×` lower than MPS) and **`647 MiB` VRAM**.
