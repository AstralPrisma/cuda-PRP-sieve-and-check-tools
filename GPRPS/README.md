# GPRPS 2.10

Generalized Proth / Riesel Prime Seeker，CUDA 检验 `k*b^n±1`。

本机默认入口：`GPRPS`（Linux sm_89）、`GPRPS.exe`（Windows sm_89）。
Linux 架构版本在当前目录；Windows 架构版本在 `Windows/`，提供 sm_86、sm_89、sm_100、sm_120。
源码为 `GPRPS_INTT.cu`，Windows 构建脚本为 `build-windows.ps1`，Linux 为 `build_multiarch_wsl.sh`。

```sh
./GPRPS --check '326*799^325799-1'
./GPRPS --checkpoint check.ckpt --checkpoint-every-bits 100000 --check '326*799^325799-1'
./GPRPS --checkpoint check.ckpt --resume-checkpoint --check '326*799^325799-1'
./GPRPS --engine-info
./GPRPS --selftest
```

Linux 预编译程序兼容 Ubuntu 22.04。CUDA 计算与 CPU PRST 的断点不互通。
`result=PRP` 只是概率素性检验通过，重要结果请另做确定性素性证明。
