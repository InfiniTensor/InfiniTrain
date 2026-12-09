# InfiniTrain 训练系统赛道（View / Stride / Transpose）CUDA 阶段性实测报告

> **硬件平台**：Iluvatar 天垓 BI-V150 32 GB (`ivcore11`, COREX 5.0.0 `clang++ 22.1.0 -x ivcore`)  
> **正式 PR 分支**：`determine123/InfiniTrain` @ `2026-fall-determine123-T2-2-1`（PR `#289`，与 InfiniOps PR `#1064` 完全隔离）  
> **已验证代码 Commit**：`277ea432fafa3adcb5f2987148e629bee080f630`（远端 8 份关键修改源码与 `git archive 277ea43` SHA-256 逐字节一致）  
> **基准对拍**：PyTorch `2.10.0` 黄金矩阵（`pytorch_golden_matrix.json`，20 组前向+反向 + 3 组报错契约，其中 `19/19` 可测用例导出至 `pytorch_golden_data.h`）  
> **原始证据目录**：`evidence/logs/277ea43/`（BI-V150 `277ea43` 全量定格实测）及 `evidence/logs/2ab2225/`（早期 `2ab2225` 基线参考）

---

## 1. `277ea43` 正确性验收结果（Fork CPU + BI-V150 CUDA 全项 PASS）

| 测试套件 | 设备 / 平台 | 通过 / 跳过 | 原始日志 / Run |
|---|---|---:|---|
| `CPU/ViewStrideTransposeTest` | GitHub Actions CPU | **11 / 11 PASS** (0 Skipped) | Fork CI `CPU Verify` `48309782927` |
| `ctest -L cpu` 全量 | GitHub Actions CPU | **324 项 0 失败** (305 实跑 PASS + 19 CUDA/基准 Skipped) | Fork CI `48309782927` |
| Fork 静态门禁 (Format / IWYU / clang-tidy) | Linux | **3 / 3 PASS** | `48309795091` / `48309794673` / `48309794454` |
| `CUDA/ViewStrideTranspose*` (`FORCE_FALLBACK=0`) | BI-V150 (`ivcore11`) | **13 PASS / 1 Skipped** (Bench 默认跳过) | `evidence/logs/277ea43/gtest_cuda_vst_277ea43.log` |
| `test_tensor_cuda` 全量 | BI-V150 (`ivcore11`) | **32 PASS / 2 Skipped / 0 Failed** | `evidence/logs/277ea43/gtest_cuda_all_tensor_277ea43.log` |
| `test_autograd_cuda` (`*Transform*:*Matmul*:*Slice*`) | BI-V150 (`ivcore11`) | **20 / 20 PASS** | `evidence/logs/277ea43/gtest_autograd_cuda_core_277ea43.log` |
| `test_autograd_cuda` 全量 (`FORCE_FALLBACK=0` 与 `=1`) | BI-V150 (`ivcore11`) | **均 143 / 143 PASS** (0 Skipped, 0 Failed) | `gtest_autograd_cuda_all_fb{0,1}_277ea43.log` |
| `test_dtype_cuda` 全量（含 Scalar / Cast 分派） | BI-V150 (`ivcore11`) | **17 / 17 PASS** | `evidence/logs/277ea43/gtest_dtype_cuda_277ea43.log` |

核心修复与验证覆盖：
- 修复 `Tensor::To(same_dtype)` 重置 `strides_` 的漏洞、CPU/CUDA `Cast` 非连续保护、CUDA 4D 外维 batch 零拷贝 `Matmul`、CUDA 非连续 `Elementwise`/`EqualsScalar` 快路径；
- 修复 `StridedFeedback` 无锁 `unordered_map` 并发访问隐患（`mu_` 互斥锁 + 按值快照 + `std::atomic<bool>`），新增 8 线程并发单测 `StridedFeedbackThreadSafety`；
- 实测发现并修复 CoreX/BI-V150 64-lane wavefront 下 `WarpMask` 设成 32 位 `unsigned` 导致 `logical_base=32` 掩码截断丢半数梯度的缺陷（改为 64 位 `unsigned long long`，使 `Float32MulBroadcastBackward{Across,Partial}LogicalWarps` 通过并达到全量 `143/143 PASS`）。

---

## 2. `277ea43` BI-V150 算子级微基准 A/B（`INFINI_TRAIN_RUN_BENCH=1`）

同二进制连续对比 `INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK=1`（强制全路径回退，hits=0 / fallbacks=631）vs `0`（零拷贝优路径，hits=631 / fallbacks=0）：

| 场景 | `FORCE_FALLBACK=1` 均值 | `FORCE_FALLBACK=0` 均值 | 加速比 | 吞吐变化 (TFLOP/s) |
|---|---:|---:|---:|---:|
| **2D `A(2048,2048)^T @ B(2048,2048)`** | `1.10493 ms` | **`0.774475 ms`** | **1.427×** | `15.55 → 22.11` |
| **3D Batched `Q(16,512,64) @ K^T`** | `0.23945 ms` | **`0.136025 ms`** | **1.760×** | `2.24 → 3.95` |
| **4D Attention `Q(4,16,512,64) @ K^T`** | `0.598734 ms` | **`0.27933 ms`** | **2.143×** | `3.58 → 7.74` |
| **4D Attention Fwd+Bwd `(4,16,256,64)`** | `0.623103 ms` | **`0.474413 ms`** | **1.313×** | — |
| **64 MiB `Transpose(0,1)` vs 拷贝** | `1.47356 ms` (P50) | **`0.003569 ms`** (P50) | **412.9×** | — |

原始日志见 `evidence/logs/277ea43/gtest_cuda_bench_fb{0,1}_277ea43.log`，产出的 CUDA 测试二进制 SHA-256 归档于 `evidence/logs/277ea43/binaries_sha256.txt`。
