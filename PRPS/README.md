# PRPS — Proth/Riesel Prime Seeker (CUDA)

Checks candidates of the fixed form **`k*2^n + 1`** (Proth) and
**`k*2^n - 1`** (Riesel) with a Fermat probable-prime test on the GPU, and can
emit a **prst-verifiable certificate** for every check.

PRPS is the base-2 specialisation of [GPRPS](../GPRPS/): the base is fixed at 2
and the exponentiation chain is reduced to `x0 = a^k` followed by `n`
squarings. That is what makes certificates cheap enough to produce on every
run, and it is why one binary covers the whole base-2 Proth/Riesel workload.

## One unified binary

Unlike the sieve tools, PRPS ships as a **single executable containing every
supported SM target** (`sm_86`, `sm_89`, `sm_100`, `sm_120`). The CUDA driver
picks the matching code at run time, so the same file runs on an RTX 30, 40 or
50 series card and on a data-centre part without a per-architecture download.

Both build scripts therefore produce exactly one artifact:

| Platform | Artifact | Runtime dependency |
| --- | --- | --- |
| Windows x64 | `PRPS.exe` | `libgmp-gw1.dll` next to it |
| Linux x86-64 | `PRPS` | system `libgmp` / `libgmpxx` |

The 1.2 Linux binary is built on Ubuntu 24.04 and requires GLIBC 2.38 and
GLIBCXX 3.4.32.  The PRPS 1.0 Linux package (GLIBC 2.34) remains the option for
Ubuntu 22.04 hosts.

No PTX is embedded, so support for a future SM architecture requires a rebuild
(or adding `-gencode arch=compute_120,code=compute_120` for driver-side JIT).

## Fast base-2 engine

PRPS 1.2 replaces the former generic exponentiation path with an engine
specialised for `N = D*M + c`, where `M = 2^(g*low)` and
`D = k*2^(n mod g) < 2^32`:

* **2-kernel Montgomery fold** instead of the former CRT → 64-bit carry array →
  three CUB scans → weighted-prefix long division chain.  The linear convolution
  output is reduced in one folded pass that keeps the redundant invariant
  `0 <= X < (D+1)*M`, so the inner loop has no conditional subtraction, no CUB
  prefix scan and no 64-bit intermediate array.
* **Hybrid `{1, 3, 5, 6} × 2^s` two-prime NTT** over `P0 = 880803841` and
  `P1 = 943718401` (chosen so that `inv(P0) mod P1 = 15`).  Outer global stages
  use single-root Montgomery twiddles; fused shared-memory tiles use `uint2`
  Harvey-Shoup twiddles.  At n = 3.5M the transform is 393,216 points instead
  of 524,288.
* **Certificates and proof notes from a GPU-resident product tree**; GMP only
  serialises the final bytes.  Sixty-six per-shape CUDA Graphs become nine
  power-of-two graphs, and the unused 127-entry sliding-window table is gone.
* A schema-2 tuning cache (`.gprps_tuning_cache`) selects `(tile_log, outer_m)`
  per GPU, so a new card is tuned once rather than on every run.

The fast path covers base 2, `n >= 128`, `D < 2^32` and at most 1,048,576 active
limbs.  Outside that envelope, or with `PRPS_FORCE_LEGACY=1`, the original
generic implementation runs instead, so the output format is unchanged.

Measured on an RTX 4060 Laptop (24 MB L2, CUDA 13.3), including certificate
generation: `4787*2^4096-1` 32.3 s → 1.06 s; `7985*2^100000-1` 17.7 s → 2.99 s;
`7985*2^1000000-1` 130.5 s → 28.70 s; `2393*2^3500000-1` 961 s → 205 s.  These
are single-host before/after measurements, not a cross-GPU scaling claim.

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
| `--force-ntt-blocks <1..4096>` | disable auto-tuning and force the NTT block cap |
| `--force-window-bits <1..8>` | disable automatic sliding-window selection |
| `--duty-percent <1..100>` | GPU duty cycle for a full check; default 100 |
| `--verify-cpp-int` | repeat `--check` independently with Boost cpp_int on the CPU |
| `--tuning-cache-dir <path>` | persistent NTT tuning cache; default `.gprps_tuning_cache` |
| `--tuning-cache-max-age-hours N` | refresh cached tuning after N hours; default 24 |
| `--no-tuning-cache` | disable the persistent tuning cache |
| `--checkpoint <path>` | save a portable SHA-256-protected check state |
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
  (50000 bits ≈ 30 s at n = 3.5M)
* resume with the same `--checkpoint` plus `--resume-checkpoint`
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
candidate, and `prst -proof cert` verifies it. Certificate sizes are roughly
437 KB at n = 3.5M; checking one takes a few seconds of CPU (it expands the
points into X and performs M squarings, not the full chain).

## Proof notes

A certificate alone is not a proof. `prst` splits that into three steps, and
the middle one — `-proof build` — has to be run by whoever checks the result,
because it is the step that ties the proof to the number being tested. The
checker therefore needs the *notes* produced during the test, not the finished
certificate.

Setting `PRPS_PROOFNOTES=<directory>` writes exactly the eleven files that
`prst -proof save 512` writes, in the same binary format.  The directory must
already exist; PRPS reports `PRPS_PROOFNOTES: cannot write ...` instead of
creating it.

| File | `type` | `index` | Value |
| --- | --- | --- | --- |
| `prst_<fp>.proof.0` | 1 | 0 | `a^k`, the first chain point |
| `prst_<fp>.proof.<count>` | 1 | `n` | the final point |
| `prst_<fp>.prod.0` … `.prod.8` | 3 | 0 … 8 | the nine level products |
| `<file>.md5` | — | — | lowercase hex MD5 of the data file |

`<fp>` in the file name is the certificate fingerprint (`N mod 3417905339`),
while the 20-byte header carries `unique_fingerprint(<fp>, "<witness>.<n>")` —
the value `prst` stamps on these files. Header layout: magic `0x9F2B3CD4`,
appid 4, type, one reserved byte, fingerprint, index, limb count, then
little-endian 32-bit limbs.

The notes come from the same product tree the certificate is built from, so
enabling them costs no extra GPU work. Roughly 4.4 MB per test at n = 3.5M
(nine products plus the two endpoints).

```bash
PRPS_POINTS=pts.bin PRPS_COUNT=512 PRPS_CERT=cert PRPS_PROOFNOTES=notes \
  ./PRPS --check 1129 2 2300001 -1 3

prst "1129*2^2300001-1" -fermat a 3 -proof build 512 cert rebuilt.cert keep
prst "1129*2^2300001-1" -fermat -proof cert rebuilt.cert
```

`keep` matters: without it `prst` deletes the notes after a successful build,
and a second run then reports the first file as missing.

Only the Fermat family is supported, which is what `k*2^n±1` work uses.
For `k*2^n-1` pick an odd `n`: with an even `n`, `k ≡ 1 (mod 3)` makes the
candidate divisible by 3 and the base-3 witness is not invertible modulo N.


## Relationship to GPRPS

`PRPS/src/PRPS.cu` is a **standalone translation unit** — the build does not
read, include or generate anything from `GPRPS/`. It was derived from GPRPS
once, by replacing the sliding-window exponentiation with the fixed
`a^k` + `n` squarings chain and adding the certificate writer; after that it
evolves on its own.

## Verified

Byte-identical certificates against `prst` at n = 1024, 4096, 4097, 100000,
1000000 and 3500000, for both `c = -1` and `c = +1`, and across `sm_89` and
`sm_120` hardware. Residues also match GPRPS's independent chain on the same
candidates. The Linux and Windows binaries produce identical residues and
identical certificate files.

The 1.2 engine was re-verified from a clean build.  `--selftest` passes on
Windows and WSL2 Linux.  For `4787*2^4096-1` the RES64 `03E0C01440B1A03C`, the
544-byte certificate, the 357,072-byte point dump and all 22 proof-note files
are byte-identical to the `prst` reference, and `prst -proof build 512` followed
by `prst -proof cert` accepts the rebuilt certificate.  The 12-case suite
(including `--force-ntt-blocks` and scale-100k/1m), nine boundary cases and an
interrupted `n = 500,000` checkpoint/resume run also match `prst`.

Proof notes were checked at two sizes: all 22 files for
`4787*2^4096-1` are byte-identical to `prst -proof save 512`, and for
`1129*2^2300001-1` (about 692,000 digits) `prst -proof build 512` accepts the
notes in 5.5 s and reproduces a certificate byte-identical to the one PRPS
wrote, whose `-proof cert` then returns the same RES64 as the check itself.
