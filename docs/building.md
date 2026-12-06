# Building on Linux and Windows

All 13 programs are CUDA C++17 applications (`GFPDIVSV` has two translation units; the other 12 are single-translation-unit builds).

By default, 11 tools build **one native executable per SM target** (`sm_86`, `sm_89`, `sm_100`, `sm_120`) so each binary stays compact and contains target-matched cubins/PTX. **`PRPS` and `GPRSV_N`** build a single unified 4-SM fatbin (`PRPS` / `PRPS.exe`, `GPRSV_N` / `GPRSV_N.exe`) covering all four architectures.

## Prerequisites

- **CUDA Toolkit (`nvcc`)**: CUDA 13.0+ (Linux release builds use Ubuntu 22.04 + CUDA 13.0.88 for `GLIBC 2.34` portability; Windows release builds use CUDA 13.3).
- **C++17 host compiler**: GCC 11+ on Linux, MSVC x64 on Windows.
- **Boost headers** (`BOOST_ROOT` pointing at the directory containing `boost/`): required by `GFPS`, `GPRPS`, `PRPS`, `GFPPS`, `GHCWPS`, `CSPS`, `GFPDIVSV`, and Windows `GFNSV`/`GHCWSV`/`GNCWSV`.
- **GMP** (`libgmp-dev` on Linux; `GMP_ROOT` with `gmp.h`, `win64\libgmp-gw1.lib`, `win64\libgmp-gw1.dll` on Windows): required only by `PRPS`.
- **CUB / CCCL**: bundled with modern CUDA Toolkits (used by `GPRPS`, `PRPS`, `GFPPS`, `GHCWPS`, `CSPS`).
- **primesieve 12.x** (optional runtime dependency only): `GPRSV_K`, `GPRSV_N`, `GNCWSV`, `GHCWSV`, `CSSV`, and `GFPDIVSV` load it dynamically if present and fall back to a built-in prime generator otherwise.

## Linux / WSL2

Build a single component (pass an output directory and optional SM targets; omitting targets builds all four):

```bash
./GFPS/scripts/build-linux.sh build/linux sm_89
./GPRPS/scripts/build-linux.sh build/linux sm_86 sm_89
./PRPS/scripts/build-linux.sh build/linux
./GFPPS/scripts/build-linux.sh build/linux sm_89
./GFNSV/scripts/build-linux.sh build/linux sm_89
./GHCWSV/scripts/build-linux.sh build/linux sm_89
```

Build the complete 13-component matrix:

```bash
./scripts/build-all-linux.sh release-assets sm_86 sm_89 sm_100 sm_120
```

Set `NVCC=/path/to/nvcc` if `nvcc` is not on `PATH`, and `BOOST_ROOT=/path/to/boost` if Boost is not installed system-wide. For portable Linux releases, build on Ubuntu 22.04 with `-Xcompiler=-static-libstdc++,-static-libgcc` and verify `GLIBC <= 2.34` with `readelf -V` / `objdump -T`.

## Windows

From a CUDA-compatible x64 MSVC Developer Command Prompt:

```bat
set BOOST_ROOT=C:\Libraries\boost_1_83_0
set GMP_ROOT=C:\Libraries\gmp
GFPS\scripts\build-windows.bat build\windows sm_89
GPRPS\scripts\build-windows.bat build\windows sm_89
PRPS\scripts\build-windows.bat build\windows
GFPPS\scripts\build-windows.bat build\windows sm_89
```

Build the complete 13-component matrix:

```bat
scripts\build-all-windows.bat release-assets sm_86 sm_89 sm_100 sm_120
```

## Smoke Validation

On hardware matching the compiled target:

```bash
./scripts/smoke-test-linux.sh release-assets sm_89
```

```bat
scripts\smoke-test-windows.bat release-assets sm_89
```

Use `cuobjdump --list-elf <binary>` to verify embedded cubin targets. See [correctness.md](correctness.md) for the full validation checklist.
