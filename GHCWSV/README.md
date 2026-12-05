# GHCWSV 1.5

Generalized Hyper-Cullen / Woodall Siever, by A.P., Dec 2026.

固定 b，扫描 n，筛选
`b^n*n^b+1`、`b^n*n^b-1`，或使用 `--sign both` 同时筛选两者。一个文件固定一个 b，包含单个符号或两种符号的剩余候选。

## 1.5：2D 共享内存分块、零局部内存溢出与 SM 自适应批量

将 GPU 核心改写为 2D 网格共享内存分块（`tile = 1024`），在块内共享缓存候选 `n` 与间隔，用寄存器 `s1..s8` 替代原局部内存 `gaps[16]` 数组，消除 `n < p` 时的 64-bit 取模，新增 `b = 2` 双乘快速路径，并按显卡 SM 数量动态放大批次预算。在 RTX 4060 Laptop 上实测提速 **1.11x–1.59x**，在 RTX 5090 上实测提速 **1.53x–2.25x**（输出 SHA-256 完全一致，v1/v2 检查点完全兼容）。

## 1.3：生成与消费流水线

更新共享质数生成流水线与批次传递，保留独立生成区域、完整消费顺序和已完成边界。Linux 发布包附带 `bin/lib/libprimesieve.so.12`，Windows 附带程序同目录的 `primesieve.dll`；不需要固定的维护者路径。原有筛选数学、双符号掩码及检查点格式不变。收益取决于候选规模与 CPU/GPU 平衡，不保证每个参数都加速。

## 1.2：动态工作集调度

借鉴 GNCWSV 的紧凑工作集重建策略：不同 n 的数量比上次调度基准减少至少20%后，在已完成且因子验证通过的 GPU 批次边界重新计算批量。质数生成使用独立的大批次，GPU逐段消费，保留未处理的尾部；不会通过重启生成器或跳过质数来加速。筛选数学、双符号掩码以及v1/v2检查点格式不变，已有文件可直接续筛。

- 默认 `--work-batching adaptive`；`--work-batching fixed` 保留1.1的固定批量策略作为对照。
- `workset-rebuild` 显示当前不同n数量和新的GPU质数批量。
- `primes_per_s` 仍为本次启动以来的平均值，保持原字段语义；`recent_primes_per_s` 为近期窗口实际质数吞吐，`p_per_s` 为边界p的推进速度，`rate_window_s` 为窗口长度。
- ETA使用约30秒的近期边界推进速度估算，启动时窗口较短；质数密度及候选变化仍会影响预测，不能当作精确完成时间。
- `gpu_batch_wall_s` 包括批次内CPU准备、CUDA传输和同步，**不是纯核函数时间**；新增 `host_accept_s` 及 `gpu_batches` 辅助诊断。

这项更新主要消除从密集候选开始时的调度滞后；本来已经稀疏的续筛不保证提速。它不把 GHCW 数学变成 GFNSV 的模根筛法。

```sh
./GHCWSV -b 7 -n 2 -N 100000 --sign +1 -P 1e8 -o hc7_plus.txt
./GHCWSV -i hc7_plus.txt -P 1e9 -o hc7_plus.txt
./GHCWSV -b 7 -n 2 -N 100000 --sign both -P 1e8 -o hc7_both.txt
./GHCWSV -i hc7_both.txt -P 1e9 -o hc7_both.txt
```

Windows 程序为 `GHCWSV.exe`。n 上下界均包含，b,n 范围2～4294967295，
一次新建最多一千万个 n。交换 b,n 是同一个数，跨项目应自行避免重复范围。

## 双符号模式

`--sign both`（也可写 `--sign +/-1`）在同一轮素数生成中处理正负两项，共用模幂/模积结果；每个符号有独立的存活位和因子槽。筛掉 `+1` 不会连带删除同一个 n 的 `-1`，反之亦然。奇偶性和代数因子预排除也分别应用。

`survivors` / `candidates` 统计完整表达式数量，另外显示 `plus`、`minus`；`n_values` 是不同 n 的数量。例如同一个 n 的两种符号都存活时计为两个候选、一个 n。双符号最多两千万个候选。

双符号结果使用 v2 文件，每行两列 `n sign`，相同 n 按 `-1`、`+1` 排序：

```text
ABC 7^$a*$a^7$b // GHCWSV v2 sieved_to=100000000 count=...
...
1000 -1
1000 +1
...
#SHA256 <64 lowercase hex digits>
```

这里只是格式示意，不能作为真实已筛选结果使用。续筛自动从文件识别模式，无需再写 `--sign`。即使后来仅剩一种符号，文件仍保留原来的 both 模式和完成边界。

旧版 v1 单符号文件可直接续筛，输出仍为 v1。不能把已有单符号文件加 `--sign both` 直接扩大成双符号：另一符号没有该筛选深度的证据，程序会拒绝这种模式变更。GHCWSV 1.0 不能读取新 v2 文件。

## 筛选与保存

- `--algorithm auto`：若整批候选的 n^b 都小于筛因子，就预计算整数系数；
  否则，小 b 使用直接路径，b>64 的奇数底数按 gcd(b,p-1) 分组，互素组走
  逆指数变换，其余组完整计算 n^b mod p。所有 p 都会处理，不遗漏不互素组。
- `--algorithm transform`：强制尝试逆指数变换；不满足条件仍完整回退。
- `--algorithm direct`：不使用变换，作为 GPU 对照路径。
- 先排除奇偶性和 gcd(b,n) 可直接证明为合数的项。这不是完整代数因子检测。
- 每个新发现的因子都在 CPU 独立验证；不把候选等于因子的质数误删。
- Ctrl+C 等待当前已提交 GPU 批次结束，只保存确实完成的素数边界。
- 默认每秒报告进度、剩余候选、吞吐和 ETA；`--progress-seconds N` 可改。
- 默认每60秒自动保存，`--checkpoint-seconds N` 可改；结束时也保存。
- 输出使用原子替换，并保留上一份 `.previous`。恢复只需候选文件，不需因子文件。
- `-O factors.txt` 可选保存因子；不能与候选输入/输出共用路径。
- `--prime-threads N` 限 1～16，默认 8；`--batch-primes N` 上限默认 65536。
  生成批量和 GPU 工作批量分离；不同 `n` 减少后默认动态增大 GPU 质数批量，`n` 按 1024 个一组在共享内存并行处理，批次预算按显卡 SM 数自动缩放；`both` 模式共用模积同时检查正负两项。
- Linux 优先加载程序旁 `lib/libprimesieve.so.12`；仅接受匹配的12.x迭代器。
  若无兼容库，auto 使用内建分段筛。Windows 可提供12.x的 primesieve.dll。
- `--cpu-reference` 是小规模参考测试模式，不调用 CUDA；不是日常性能模式。
- `--selftest` 在 GPU 上验证252组模运算与变换，覆盖接近2^62的筛因子。

文件格式示例（末尾实际 SHA256 不可省略）：

```text
ABC 7^$a*$a^7+1 // GHCWSV v1 sieved_to=100000000 count=...
...
#SHA256 <64 lowercase hex digits>
```

勿手工修改筛选边界或删除行。截断、损坏、重复/乱序候选及参数不匹配会被拒绝。
空候选文件也是有效的完成状态；文件名中的深度不参与恢复，实际读取头部边界。

## 转换为单候选文件

```sh
python scripts/ghcw_to_cands.py hc7_plus.txt --out-dir cands7 --nmin 2 --nmax 5000
python scripts/ghcw_to_cands.py hc7_both.txt --out-dir network_cands --network
python scripts/ghcw_to_cands.py hc7_both.txt --out-dir minus_only --sign=-1
```

每个 TXT 含一行 `b^n*n^b±1`，供 GHCWPS 使用。转换器不上传服务器。
加 `--network` 可导出 Prime Seeker 的两行任务格式，不自动联网或上传。
转换器支持 v1/v2，默认导出文件中全部符号；`--sign=+1/-1` 可只导出一侧。文件名的 S/R 后缀与表达式逐项对应，不会覆盖同一个 n 的另一符号。

## 构建与验证

1.2 的更新验证、性能对照和限制见 `VALIDATION_1.2.md`，原始报告在 `validation/adaptive-1.2/`。Windows/Linux各四个原生目标发布于仓库的 v2026.09.12 Release；实际GPU验证限本机 sm_89。下面的1.1记录作为历史验证范围保留。

附带 Windows 和 Ubuntu22.04+ x86-64 原生程序，各平台分别提供 sm_86、sm_89、sm_100、sm_120 四个文件。
1.1 的八个原生构建均检查目标架构、UTF-8、help/version及CPU参考路径。Windows和WSL的 sm_89 构建在同一台 RTX4060 Laptop 上完成双符号GPU对照和中断续筛测试；其他架构仅交叉编译，未实机验证。构建使用 CUDA13.3；驱动仍须支持目标 GPU。

安装 CUDA Toolkit、Boost 头文件、CMake 和 C++编译器后：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;89;100;120"
cmake --build build --config Release --parallel 2
```

需要 Ubuntu22.04 兼容性时，请在22.04或相应容器内构建；仅静态链接
libstdc++ 并不能消除较新 glibc 的依赖。1.1验证见 VALIDATION_both_20260913.md；VALIDATION.md保留之前版本的验证范围。

素数流水线和 Montgomery 模运算继承 GNCWSV / GPRSV；其 mtsieve 来源保留
Mark Rodenkirch 等原作者信息。许可证 GPL-2.0-or-later。

横幅规则：筛法在 main 开头打印；PRP 检查器仅 help/usage 打印。Windows 控制台使用 UTF-8，非 ASCII 横线以显式 UTF-8 字节表示。
