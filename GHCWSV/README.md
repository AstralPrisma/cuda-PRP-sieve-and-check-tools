# GHCWSV 1.8 — Generalized Hyper-Cullen / Woodall CUDA 筛分器

筛选 `b^n * n^b ± 1`（`2 <= b, n <= 2^32 - 1`），支持 `+1`、`-1` 或双符号 `both` 同筛及 SHA-256 校验存档续筛。

## 1.7 核心优化（RTX 4090 审计与两轮剥洋葱优化）

1. **GPU 统一分类与 Warp-Ballot 流紧缩 (`prepare_general_kernel`)**：
   - 彻底移除主机端 `std::partition` + 可分页 `ordered` 拷贝（恢复 `PinnedPrimeRegionPool` 零拷贝异步 H2D）。
   - 对 `q`-th 次幂剩余筛过滤掉的素数（如 `b=7` 滤除 `85.7%`、`b=77` 滤除 `88.3%`）在 GPU 端原地通过 `__ballot_sync + __popc` 流紧缩剔除，彻底消除旧版直接路径 `85%–94%` 死线程导致的 warp 分歧浪费。
2. **精确极大阶约简部分变换 (`b = u' * v`) + 通用 `R^{-(v-1)}` 原始 Montgomery 域**：
   - 将 `b = 2^k * b_odd` 写为 `G = gcd(b_odd, p-1)`、`v = 2^k * G`、`u' = b_odd / G`，在 `coprime_odd_b` 验证 `b^((p-1)/G) == 1 (mod p)` 的前提下求解奇数逆元 `d = (u')^{-1} mod ((p-1)/G)`，化归为 `n^v == ±(b^{-d})^n (mod p)`（对 `b=77` 将 `v=77` 降为 `v=7`/`v=11`，并对复合偶底 `b=6,10,12,14` 首次启用部分变换）。
   - 在原始整数域通过 `R^{-(v-1)}` 预缩放直接计算 `n^v * R^{-(v-1)}`，每候选省去 3–4 次 64 位模乘，并统一 `v=1` 与 `v>1` 匹配形式。
3. **`b = 2` 专用 Mod-8 二次剩余跳筛 + 降序 3-IMAD Shift-Barrett + 2-Way ILP**：
   - 按 `p mod 8` 精确分流 `ns_even` / `ns_odd`（单符号跳过精确 50% 素数/候选对，双符号跳过 33%–37.5% 工作量）。
   - 降序步进 `2^{-n} -> 2^{-(n-g)} = (2^{-n} << g) mod p` 采用严格证明闭合于 `[0, 3p)` 的精确 3-IMAD Shift-Barrett（全 62 位素数范围有效），配合 `HighP` 寄存器内即时 `n^2`（省去 8 KB `sh_coeff` 与主机系数重算上传）与 `LowP` 降序有限差分 `n^2 -= g*(2n-g)`，再叠加密集 2-Way 双素数锁步 ILP，纯 GPU 速率达 **`1.456 Tpairs/s`**。
4. **多块连续流式遍历 + 16 槽片上共享内存步长表 + 双流异步环与紧凑命中缓冲**：
   - 将 `u1..u16` 移入 `18 KiB` 片上 SMEM（释放 16 个寄存器、`V1_TILE=512` 维持 5 blocks/SM），`sieve_partial` 改用 `64t × PART_TILE=256` 精细切片打满 128 SM；消除 `sh_gap`、`sh_coeff` 与二次同步屏障。
   - 双非阻塞流异步环 + `16 B/hit` 紧凑 GPU 命中缓冲，彻底消除命中时 10 MB 同步 D2H/H2D 与全量 `std::gcd` 重扫；`--verify` / `accept` 按 `(gi, sign, p)` 确定性最小因子落盘。
5. **零 Boost 依赖与跨平台加固**：
   - `ghcw_model.hpp` 将未使用的 Boost `cpp_int` 置于 `#ifdef GHCW_MODEL_WITH_BOOST` 门控后，Linux GCC 11+ 与 Windows MSVC 均可单命令零外部依赖直接编译。
   - 新增全生产核 `--selftest`（覆盖 `b=2,3,4,6,7,10,77,325` 及 `p > 3e16..2^62-1` 真实因子核验）、干净 `--version` 与 `--engine-info`；修复 `PrimeStream` worker 线程 `cudaSetDevice`、`cudaHostAllocPortable`、`mul_mod_host` MSVC `_udiv128` 保护、零正则快速读写及 Windows `MoveFileExW` 重试原子落盘。

## RTX 4090 实测性能（9 组交错配对 `A→B→B→A`，95% CI）

全部 11 项生产场景、5 项 `--cpu-reference`（`b=2,6,7,10,77`）、3 项 `p > 3e16` 及续筛校验均与 1.6 `cmp -s` 100% 逐字节一致：

| 场景 | 1.6 GPU 耗时 | 1.7 GPU 耗时 | **GPU 加速 (95% CI)** | **端到端 Wall 加速 (95% CI)** | 1.7 吞吐 |
|---|---:|---:|---:|---:|---:|
| `b=7` `both` (`1e12`, `n=27.7k`) | 4.226s | **0.992s** | **4.263x** `[4.196..4.287]` | **2.868x** `[2.822..2.941]` | 404.2 Gp/s |
| `b=7` `both` (`1e14`, `n=27.7k`) | 4.153s | **0.894s** | **4.651x** `[4.629..4.666]` | **2.994x** `[2.970..3.039]` | 384.2 Gp/s |
| `b=77` `both` (`1e12`, `n=10.9k`) | 4.021s | **0.592s** | **6.783x** `[6.675..6.858]` | **3.725x** `[3.586..3.772]` | 399.9 Gp/s |
| `b=77` `both` (`1e14`, `n=10.9k`) | 4.009s | **0.559s** | **7.171x** `[7.066..7.272]` | **3.674x** `[3.589..3.769]` | 363.5 Gp/s |
| `b=2` `both` (`1e10`, `p <= n^2`) | 1.936s | **0.326s** | **5.940x** `[5.938..5.945]` | **2.867x** `[2.835..2.925]` | 683.0 Gp/s |
| `b=2` `both` (`1e12`, `n=64k`) | 5.184s | **0.911s** | **5.690x** `[5.682..5.700]` | **3.627x** `[3.598..3.673]` | **1.018 Tp/s** |
| `b=2` `both` (`1e14`, `n=64k`) | 5.030s | **0.806s** | **6.253x** `[6.171..6.287]` | **3.752x** `[3.684..3.843]` | 985.6 Gp/s |
| `b=2` `+1` (`1e12`, `n=34.8k`) | 3.911s | **0.438s** | **8.927x** `[8.900..8.942]` | **4.008x** `[3.946..4.099]` | **1.150 Tp/s** |
| `b=2` `-1` (`1e12`, `n=30.7k`) | 2.280s | **0.305s** | **7.472x** `[7.242..7.507]` | **2.898x** `[2.825..2.942]` | **1.456 Tp/s** |
| `b=7` 大规模 (`1e12`, `n=99.4k`) | 1.019s | **0.321s** | **3.176x** `[3.172..3.180]` | **1.936x** `[1.913..1.955]` | 448.8 Gp/s |
| `b=2` 大规模 (`1e12`, `n=213k`) | 0.999s | **0.270s** | **3.706x** `[3.699..3.711]` | **2.096x** `[1.950..2.169]` | **1.145 Tp/s** |

全 4 架构（`sm_86`、`sm_89`、`sm_100`、`sm_120`）均通过 `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` 与零编译警告验收。

## 常用命令与构建

```sh
./GHCWSV --selftest
./GHCWSV --version
./GHCWSV --engine-info
./GHCWSV -b 7 -n 2 -N 500000 --sign both -P 1e12 -o ghcw_b7.txt
./GHCWSV -i ghcw_b7.txt -o ghcw_b7.txt -P 2e12

# 单命令零依赖构建（CUDA 12.8+ / 13.3，C++17，无需 Boost）
nvcc -O3 -std=c++17 --default-stream per-thread -arch=sm_89 -Xcompiler=-pthread GHCWSV.cu -ldl -o GHCWSV_sm_89
```

Windows MSVC 加 `-Xcompiler=/utf-8 -Xcompiler=/Zc:preprocessor`（无需 `-ldl`）。遵循 GPL-2.0-or-later。
