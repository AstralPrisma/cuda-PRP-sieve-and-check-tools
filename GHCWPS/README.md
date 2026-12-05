# GHCWPS 1.4

Version 1.4 同步升级共享的 `fast_montgomery_core.cuh`（融合进位归约/回填、4-bit CUDA Graph 批发射、`tile4096` 与 SM 感知外层块大小），在 RTX 4060 Laptop 与 RTX 5090 上实测提速 **1.11x–1.15x**，现有断点完全兼容。

新增 `--radix-bits auto|15|18|21`，默认按精确 CRT/进位上界及已验证的显卡区间选择。
现有15/18-bit断点继续按原位宽恢复，21-bit断点使用独立格式标记。
不满足范围或没有明确收益时保留原路径；21-bit不适合当前百万位规模。
本机约18.9万位完整对照中，21-bit减少一个NTT长度档位，吞吐提高约40%；
该结果不能推广为全部输入或全部显卡的固定提升。

Generalized Hyper-Cullen / Woodall Prime Seeker, by A.P., Dec 2026.

用于 `b^n*n^b±1` 的 Fermat PRP
检验，复用 GFPPS 的整数 NTT / Montgomery 算术；PRP 不是素性证明。

```sh
./GHCWPS --check '7^118330*118330^7+1' --checkpoint hc_7_118330.ckpt
./GHCWPS --check '7^118330*118330^7+1' --checkpoint hc_7_118330.ckpt --resume-checkpoint
```

Windows 使用 `GHCWPS.exe`，表达式用双引号。`b,n` 均为十进制整数，范围
2～4294967295；实际数的位数另受 NTT 容量限制，构数前检查大小。

- Ctrl+C 保存安全边界；默认每100000 bit保存并打印进度。
- `--checkpoint-every-bits`、`--progress-every-bits` 分别调整保存/输出间隔。
- `--max-bits N` 仅推进 N bit，用于有限测试；结果 PARTIAL 不是 PRP。
- 断点含参数、模数哈希、完整状态 SHA256；不同项目或表达式的断点不能混用。
- 已存在断点必须明确 `--resume-checkpoint`，否则拒绝覆盖。
- 默认底数2；`--witness 2..255` 可调整。
- `--verify-cpp-int` 独立核对小数的完整/部分余数，限8192 bit。
- `--cpu-reference` 只用于小规模测试，不调用 CUDA，不是优化过的 CPU PRP 工具。
- 程序会直接排除显然为偶数和由 gcd(b,n) 导致可代数分解的候选。

与筛法配合时，使用 GHCWSV 目录中的 `ghcw_to_cands.py` 生成独立表达式文件。
Prime Seeker 网络项目使用独立 GHCWPS 任务格式，见统一客户端文档。

算术代码来自 GFPPS / GPRPS，保留 GPL-2.0-or-later 许可证。CUDA Toolkit 和
Boost 头文件用于编译；运行需要兼容的 NVIDIA 驱动。

发布包提供 Windows（CUDA 13.3）和 Ubuntu 22.04+ x86-64（CUDA 12.8，GLIBC 2.34）原生程序，各平台包含 `sm_86`、`sm_89`、`sm_100`、`sm_120` 四个目标；`sm_89`（RTX 4060 Laptop）与 `sm_120`（RTX 5090）均已实机核对余数一致。也可以通过 CMake 自行重建：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;89;100;120"
cmake --build build --config Release --parallel 2
```

Windows 请在已配置 MSVC/CUDA 的终端运行，按需要向 CMake 指定 Boost 路径。
Linux 若需要兼容 Ubuntu22.04，应在对应系统/容器内构建。测试记录见 VALIDATION.md。

横幅规则：筛法在 main 开头打印；PRP 检查器仅 help/usage 打印。Windows 控制台使用 UTF-8，非 ASCII 横线以显式 UTF-8 字节表示。
