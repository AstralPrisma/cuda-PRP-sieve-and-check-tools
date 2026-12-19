# GNCWSV 1.3.0 — 广义 (Near) Cullen / Woodall GPU 筛分器

固定底数 `b`，筛选 `a*b^a ± 1`（模式 1/2）与 Near-CW `a*b^(a±1) ± 1`（模式 3/4/5/6），支持单模式及任意多模式联合筛分。

## 1.3.0 核心优化（RTX 4090 审计与两轮剥洋葱优化）

1. **多模式同指数格点融合 (`FusedGpuSieve`)**：
   - 将同奇偶指数格点的多模式（如 Near `3456` 四模式、CW `12` 双模式，或偶底全 6 模式）融合为**单次 GPU 核函数与单条递推链**；使用单次无分支范围过滤器 `((rc-(e-1)) <= 2) | (((p+1-e)-rc) <= 2)` 同批检测全部模式。
   - 相比 1.2.0 分 4 个独立 `GpuSieve` 串行退休，免除 4 遍 setup 与 4 遍模乘，同时将 Near `3456` 联合稀疏存活密度提高约 4 倍，显著缩小平均步长（`avg_gap: 14.5 → 3.93`，`g=1` 占比升至 `25.1%`）。
2. **稠密期 5-IMAD 小常数 Barrett + 2-Way ILP 双素数锁步 (`gncwsieve_dense_fused_kernel`)**：
   - 彻底移除旧版每素数线程 0 串行 setup 与 `__syncthreads()`，改为每线程双素数锁步（2-way ILP）掩盖 IMAD 流水线延迟。
   - 当步进常数 `c <= 2^27` 且 `p * c < 2^63`（覆盖 `b=77` 直至 `p = 1.55e15`）时，启用严格证明闭合于 `[0, 2p)` 的 5-IMAD `barrett5_lazy` 递推，纯核函数达到 `846 G steps/s`（RTX 4090）。
3. **自适应双路径稀疏引擎 (`sparse-hot8-256t` + `sparse-shoup64-l2`)**：
   - **联合稀疏高密工作集（如 Near `3456`）**：启用 `128t × 8 blk/SM`（32 warps/SM）的精确 `__umul64hi` 64 位 Shoup 递推（全范围 `p < 2^62` 无截断误差），`g=1` 走 5-IMAD Barrett，`g=2..7` 驻留 12 KiB 共享内存，`g > 7` 按 L2 预算常驻 72 MB L2。
   - **深度稀疏单模式工作集（如单模式 `m=1`, `avg_gap > 6`, `max_gap > 40`）**：自动切换 `256t × 5 blk/SM`（40 warps/SM）的 8 字节高占用 Montgomery 稀疏内核（`p < 2^44` 走 `mm44_mul`，`p >= 2^44` 走纯 `__umul64hi` `mm64_mul`），10 个热点步长（20 KiB SMEM）驻留片上，步长 ≤ 127 零桥接直跳。
4. **零软除模 setup 与主机可靠性加固**：
   - 主机预计算 `uint2{s, tail}` 逆元表 + 62 位魔数除法 `udiv64_const_62`，配合 3 步 `(3*p)^2` 牛顿 `ninv` 与单周期 `rcp.approx.f32` `newton64_x2`，消除热路径 64 位软除模 `CALL/MUFU`。
   - **修复 1.2.0 多模式双流致命崩溃缺陷**：在 60 秒周期存档 `save_multi()` 与紧缩重建前强制 `drain_all()`，根除 `CUDA pipeline must be drained before download` 崩溃。
   - 快速缓冲序列化（替换逐行 `std::ostringstream`）、Windows `FlushFileBuffers` + `MoveFileExW` 重试原子落盘、POSIX `fsync` 兼容保护、`WIN32_LEAN_AND_MEAN` / `#undef near/far/small`、MSVC `_udiv128` 保护、新增 `--selftest`（42 项含 `p > 3e16..2^62-1` 真实大因子核验）与 `--engine-info`。

## RTX 4090 实测性能（9 组交错配对 `A→B→B→A`，95% CI）

测试环境：RTX 4090（128 SM，72 MB L2），`b=77, a=1000..200000`，全部结果与 1.2.0 `cmp -s` 100% 逐字节一致：

| 场景 | 1.2.0 耗时 | 1.3.0 耗时 | 端到端加速 (95% CI) | 1-Stream 纯核函数加速 (95% CI) |
|---|---:|---:|---:|---:|
| 单模式 `m=1` 稠密 (`1e12`, `s1`) | 1.021s | 0.754s | **1.372x** `[1.323..1.397]` | **1.822x** (`0.388s → 0.213s`) |
| 四模式 `3456` 稠密 (`1e12`, `s2`) | 2.890s | 0.967s | **2.988x** `[2.925..3.028]` | **~5.7x** (`0.270s` 融合核) |
| 单模式 `m=1` 稀疏 (`1e12`, `s1/s2`) | 1.843s / 1.657s | 1.577s / 1.466s | **1.178x / 1.123x** | **1.226x** (`0.807s → 0.659s`, `54.9M p/s`) |
| 单模式 `m=1` 稀疏 (`1e14`, `s1/s2`) | 1.801s / 1.624s | 1.549s / 1.481s | **1.158x / 1.097x** | **1.315x** (`0.759s → 0.577s`, `53.6M p/s`) |
| 四模式 `3456` 稀疏 (`1e12`, `s2`) | 4.011s | 2.804s | **1.432x** `[1.411..1.455]` | **~1.65x** (`18.2M p/s` 融合) |
| 四模式 `3456` 稀疏 (`1e14`, `s2`) | 3.835s | 2.619s | **1.466x** `[1.445..1.476]` | **~1.85x** (`18.1M p/s` 融合) |

全 4 架构（`sm_86`、`sm_89`、`sm_100`、`sm_120`）均通过 `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` 与零编译警告验收。

## 常用命令

```sh
# 自检（覆盖全部 6 模式、融合 3456、稠密/稀疏及 p > 3e16..2^62-1 真实因子）
./GNCWSV --selftest
./GNCWSV --version
./GNCWSV --engine-info

# 单模式筛选
./GNCWSV -b 77 -a 1000 -A 200000 -m 1 -P 1e12 -o m1.txt

# 四类 Near 融合联合筛选
./GNCWSV -b 77 -a 1000 -A 200000 -m 3456 -P 1e12 -o near_3456.txt

# 续筛（自动恢复模式集合与 SHA-256 校验边界）
./GNCWSV -i near_3456.txt -P 2e12 -o near_3456.txt
```

## 构建

源码：`GNCWSV.cu`、`gncw_multi.hpp`、`sha256.hpp`、`console_utf8.hpp`（C++17，CUDA 12.8+ / 13.3，兼容 Linux GCC 与 Windows MSVC）：

```sh
nvcc -O3 -std=c++17 --default-stream per-thread -arch=sm_89 -Xcompiler=-pthread GNCWSV.cu -ldl -o GNCWSV_sm_89
```

Windows MSVC 加 `-Xcompiler=/utf-8 -Xcompiler=/Zc:preprocessor`（无需 `-ldl`）。遵循 GPL-2.0-or-later。
