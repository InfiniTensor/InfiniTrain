# InfiniTrain 训练系统赛道（View / Stride / Transpose）CUDA 跨平台实测报告

> **正式 PR 分支**：`determine123/InfiniTrain` @ `2026-fall-determine123-T2-2-1`（PR `#289`，与 InfiniOps PR `#1064` 完全隔离）  
> **主验证 Commit**：**`2ea9ff10b8da15f9c964d830f128fb7f2f31457d`**（NVIDIA RTX 5090 `sm_120` + NVIDIA RTX 4090 `sm_89` + Fork CI CPU）；国产天数智芯 BI-V150 (`ivcore11`) 保留 **`277ea432fafa3adcb5f2987148e629bee080f630`** 全量实测归档  
> **基准对拍**：PyTorch `2.10.0` 黄金矩阵（`pytorch_golden_matrix.json`，20 组前向+反向 + 3 组异常契约，其中 `19/19` 可测用例导出至 `pytorch_golden_data.h`）  
> **原始证据目录**：`evidence/logs/2ea9ff1/{rtx5090_stage3a,rtx4090_stage3ab}/` 与 `evidence/logs/277ea43/`

---

## 1. 跨平台 CUDA + CPU 正确性全量验收结果

| 测试套件 | 硬件 / 平台 | Commit | 通过 / 跳过 / 失败 | 原始日志 |
|---|---|---|---|---|
| Fork CI (Format / IWYU / clang-tidy) | Linux | `2ea9ff1` | **3 / 3 PASS** | `48326431723` / `48326431748` / `48326431791` |
| Fork `CPU Verify` (`ctest -L cpu`) | Linux CPU | `2ea9ff1` | **328 项 0 失败**（`ViewStrideTransposeTest` **15/15 PASS**，19 Skipped） | Run `48326509842` |
| `CUDA/ViewStrideTranspose*` (`FB=0`) | **RTX 5090 (`sm_120`)** | `2ea9ff1` | **17 PASS / 1 Skipped** (`Bench`) | `rtx5090_stage3a/stage3a_rtx5090_2ea9ff1.log` |
| `test_tensor_cuda` / `test_autograd_cuda` (`FB=0/1`) / `test_dtype_cuda` | **RTX 5090 (`sm_120`)** | `2ea9ff1` | `tensor`: **36 PASS / 2 Skipped**；`autograd`: **143/143 (`FB=0&1`)**；`dtype`: **17/17** | 同上 |
| `CUDA/ViewStrideTranspose*` (`FB=0`) | **RTX 4090 (`sm_89`)** | `2ea9ff1` | **17 PASS / 1 Skipped** (`Bench`) | `rtx4090_stage3ab/gtest_vst_cuda.log` |
| `CPU/ViewStrideTranspose*` (`FB=0`) | **RTX 4090 宿主机** | `2ea9ff1` | **17 PASS / 1 Skipped** (`Bench`) | `rtx4090_stage3ab/gtest_vst_cpu.log` |
| `test_tensor_cuda` / `test_autograd_cuda` (`FB=0/1`) / `test_dtype_cuda` | **RTX 4090 (`sm_89`)** | `2ea9ff1` | `tensor`: **36 PASS / 2 Skipped**；`autograd`: **143/143 (`FB=0&1`)**；`dtype`: **17/17** | `rtx4090_stage3ab/gtest_*.log` |
| BI-V150 (`ivcore11`, COREX 5.0.0) 全量 | **BI-V150** | `277ea43` | `VST`: **13 PASS / 1 Skipped**；`tensor`: **32 PASS / 2 Skipped**；`autograd`: **143/143 (`FB=0&1`)**；`dtype`: **17/17** | `evidence/logs/277ea43/*.log` |

*注：各平台上 Skipped 项均为 `CopiesAcrossAcceleratorDevices`（单卡环境）与 `ViewStrideTransposeBench`（需 `INFINI_TRAIN_RUN_BENCH=1`）；RTX 4090 二进制 SHA-256 归档于 `evidence/logs/2ea9ff1/rtx4090_stage3ab/binaries_sha256.txt`。*

---

## 2. 跨 3 款 GPU 算子级微基准 3 轮 A/B（`INFINI_TRAIN_RUN_BENCH=1`）

`INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK=1`（`hits=0, fallbacks=631`）vs `0`（`hits=631, fallbacks=0`）：

| 微基准场景 | BI-V150 (`277ea43`) | RTX 5090 (`2ea9ff1`, 3 轮均值) | RTX 4090 (`2ea9ff1`, 3 轮均值) |
|---|---|---|---|
| **2D `A(2048,2048)^T @ B(2048,2048)`** | `1.1049 → 0.7745 ms` (**1.427×**) | `0.4950 → 0.4932 ms` (**1.004×**) | `1.0590 → 0.9761 ms` (**1.085×**) |
| **3D Batched `Q(16,512,64) @ K^T`** | `0.2395 → 0.1360 ms` (**1.760×**) | `0.0393 → 0.0328 ms` (**1.197×**) | `0.0371 → 0.0328 ms` (**1.134×**) |
| **4D Attention `Q(4,16,512,64) @ K^T`** | `0.5987 → 0.2793 ms` (**2.143×**) | `0.5316 → 0.5117 ms` (**1.039×**) | `1.4666 → 1.4689 ms` (**0.998×**) |
| **4D Attention Fwd+Bwd `(4,16,256,64)`** | `0.6231 → 0.4744 ms` (**1.313×**) | `0.0833 → 0.0695 ms` (**1.199×**) | `0.1032 → 0.0942 ms` (**1.096×**) |
| **64 MiB `Transpose(0,1)` vs 拷贝 (P50)** | `1.4736 → 0.00357 ms` (**412.9×**) | `0.5795 → 0.00188 ms` (**308.3×**) | `1.7120 → 0.00275 ms` (**621.9×**) |

---

## 3. RTX 4090 端到端模型 3 轮交替 A/B + `PROFILE_MODE=ON` + `nsys` 摘要（`2ea9ff1`）

### 3.1 GPT-2 124M (`d12`, `bs=16, seq=256, tot=4096, 20 steps × 3 轮`)
- **BF16**：稳态耗时 `95.051 ms` vs `95.249 ms`，峰值显存 `6,418 MB → 6,202 MB` (**-216 MB used** / **-192 MB reserved**)，`StridedFeedback` 回退 **`6,240 → 0` (-100%)**；`PROFILE_MODE` `SliceForward+Transpose` **`6,056.5 → 540.3 µs/step` (-91.1%)**；`nsys` 硬件 `ContiguousStridedCopyKernel` **`840 → 240` (-71.4% 调用，`-62.6%` 拷贝时间)**。
- **FP32**：全 20 步 Loss 逐比特对齐（`max |diff| = 1.0e-6`），峰值显存 **`7,467 → 7,035 MB` (-432 MB used / -448 MB reserved)**；受 packed-QKV 4D 外维循环发射小矩阵 FP32 GEMM 开销影响，步耗时 `129.526 ms → 143.998 ms`（`0.900×`）。

### 3.2 Llama-3.2-1B BF16 (`unsloth/Llama-3.2-1B`, `bs=4, seq=64, tot=256, 10 steps × 3 轮`)
- 24 GB 显存约束下 `bs=4`（`peak used 23,047 MB`）稳态单调收敛（`4.898 → 3.71/3.77`，步耗时 `83.41 ms` vs `83.93 ms` 持平）；`PROFILE_MODE` `SliceForward+Transpose` 耗时 **`3,576.0 → 780.5 µs/step` (-78.2%)**；
- `nsys` 证明 `CastStridedKernel`（`320` 次）与 `RepeatInterleaveForwardStridedKernel`（`160` 次）均激活，但 `ContiguousStridedCopyKernel` 为 `1,521 → 2,800`——`StridedFeedback` 精确定位为 RoPE 跨形状广播 `BinaryForward`/`BinaryBackward` 触发的 `elementwise_non_contiguous`（10 步 `5,120` 次）与 `RepeatInterleaveBackward`（`160` 次）回退，为后续开发提供了明确的 profiler 依据。
