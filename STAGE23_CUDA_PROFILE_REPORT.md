# InfiniTrain 训练系统赛道（View / Stride / Transpose）阶段 2+3 国产卡实测报告

> **硬件平台**：Iluvatar 天垓 BI-V150 32 GB (`ivcore11`, COREX 5.0.0 `clang++ 22.1.0 -x ivcore`)  
> **隔离分支**：`InfiniTrain` 分支 `2026-autumn-determine123-train-1`（与 InfiniOps PR `#1064` 完全隔离）  
> **基准对拍**：PyTorch `2.10.0` 黄金矩阵（`pytorch_golden_matrix.json`，14 组一元 + 5 组 Matmul + 3 组报错契约）  
> **原始证据目录**：`10_训练系统赛道_ViewStrideTranspose/stage23_cuda_evidence/logs/`

---

## 1. 正确性验收结果（CPU + CUDA 双端 100% PASS）

| 测试套件 | 设备 | 通过 / 总数 | 耗时 | 原始日志 |
|---|---|---:|---:|---|
| `CPU/ViewStrideTranspose*`（含 PyTorch 黄金对拍） | CPU | **7 / 7 PASS** (19/19 黄金用例) | < 0.05 s | `gtest_cpu_golden.log` |
| `CUDA/ViewStrideTranspose*`（含 PyTorch 黄金对拍） | BI-V150 (`ivcore11`) | **7 / 7 PASS** (19/19 黄金用例) | **6 ms** | `gtest_cuda_golden.log` |
| `test_tensor_cuda` 全量 | BI-V150 (`ivcore11`) | **26 / 26 PASS** (2 Skipped: 多卡/压测) | **28 ms** | `gtest_cuda_all_tensor.log` |
| `test_autograd_cuda` (`*Transform*:*Matmul*:*Slice*`) | BI-V150 (`ivcore11`) | **20 / 20 PASS** | **29 ms** | `gtest_autograd_cuda_core.log` |

覆盖验证项：
- 零拷贝 `View` / `Transpose` / `Slice` 的 `Dims()`、`Strides()`、`StorageOffset()`、`IsContiguous()`、`same_storage`（底层 `TensorBuffer` 指针复用）与 PyTorch 2.10.0 逐项完全一致；
- 2D / 3D / 4D 转置（含负维、自转置、链式转置）、`Transpose -> 合法 View`（零拷贝合并连续尾维）、`Transpose -> 非法 View`（显式抛出 `std::runtime_error`）、`Reshape` 自动回退拷贝、`Slice` 负步长/越界显式报错；
- 全部 19 组一元 + Matmul 用例的 **Forward 输出与 Backward 梯度** 在 CPU 与 BI-V150 上与 PyTorch 2.10.0 逐元素对拍全部通过。

---

## 2. 阶段 3 性能 Profile：`Contiguous-Copy` vs `Zero-Copy CUBLAS_OP_T`（同二进制 A/B）

在 BI-V150 上通过环境变量 `INFINI_TRAIN_DISABLE_ZERO_COPY_MATMUL=1`（回退 `ContiguousForward` 拷贝后 GEMM）vs `0`（零拷贝直接向 `ixblasGemmEx` / `ixblasGemmStridedBatchedEx` 传 `CUBLAS_OP_T` + `lda/ldb` + `batch_stride`）实测 30 次迭代（5 次 warmup）：

| 场景 | Contiguous-Copy P50 (ms) | Zero-Copy `CUBLAS_OP_T` P50 (ms) | 加速比 | 吞吐变化 (TFLOP/s) | 额外拷贝显存 |
|---|---:|---:|---:|---:|---:|
| **2D `A(2048,2048)^T @ B(2048,2048)`** | 1.0916 ms | **0.7709 ms** | **1.416×** | 15.74 → **22.29** | 16 MiB → **0 B** |
| **3D Batched `Q(16,512,64) @ K^T`** | 0.2268 ms | **0.1302 ms** | **1.742×** | 2.37 → **4.12** | 2 MiB → **0 B** |
| **4D Attention `Q(4,16,512,64) @ K^T`** | 0.5868 ms | **0.2726 ms** | **2.152×** | 3.66 → **7.88** | 8 MiB → **0 B** |
| **4D Attention Fwd+Bwd `(4,16,256,64)`** | 0.7451 ms | **0.4581 ms** | **1.626×** | — | 前反向零拷贝 |

### 非连续元数据 vs 实拷贝带宽基线（64 MiB `4096×4096 FP32`）
- 零拷贝 `Transpose(0, 1)` 元数据视图耗时：**0.00285 ms（2.85 µs）**；
- `Contiguous()` 实拷贝耗时：**1.467 ms**（有效读写带宽 **91.5 GB/s**）；
- 零拷贝视图相对实拷贝加速 **514×** 且零额外显存分配。

---

## 3. 关键工程实现摘要
1. `infini_train/src/kernels/cuda/slice.cu`：CUDA `SliceForward` 零拷贝视图 + 显式越界/负步长校验 + `SliceBackward` 非连续保护。
2. `infini_train/src/kernels/cuda/matmul.cu` + `autograd/matmul.cc` + `kernels/cpu/matmul.cc`：`PrepareBlasMatrix` 自动识别 2D/3D/恒定 batch stride 4D 转置布局并直接映射为 `CUBLAS_OP_T` / `CUBLAS_OP_N` + `lda/ldb` + `batch_stride`（覆盖 Forward、`MatmulBackwardInput`、`MatmulBackwardOther`）；非 BLAS 步长自动安全回退 `ContiguousForward`。
3. `CMakeLists.txt` + COREX 5.0.0 轻量兼容层（`USE_COREX=ON`，默认 `OFF` 不影响 NVIDIA `nvcc` 构建）：支持国产天数智芯 BI-V150 (`ivcore11`) 原生编译与运行 InfiniTrain CUDA 后端。

