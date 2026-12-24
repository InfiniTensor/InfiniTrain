# 参考资源说明（REFERENCE.md）

本文件按照《2026 秋季启元人工智能大赛诚信守则（HONOR_CODE.md）》第二条要求，完整披露本次 **InfiniTrain View / Stride / Transpose 功能开发（T2-1）** PR 开发过程中参考的外部开源项目、学术论文与官方技术规范。本 PR 提交的全部代码均由参赛团队基于 C++20 / CUDA 独立设计与编写，未直接复制任何第三方源码文件。

---

## 参考资源 1：PyTorch（`pytorch/pytorch`）

1. **参考开源项目/资源名称**：PyTorch
2. **参考资源链接**：https://github.com/pytorch/pytorch
3. **参考的具体内容（含具体位置）**：
   - `c10/core/TensorImpl.h`、`c10/core/StorageImpl.h`：物理存储（`Storage`）与逻辑张量元数据（`sizes`、`strides`、`storage_offset`）解耦架构，以及原子 `_version` 计数器设计。
   - `aten/src/ATen/TensorUtils.cpp`、`aten/src/ATen/native/TensorShape.cpp`：Chunk-based `computeStride` / `computeStrideProps` 视图步长推导算法，以及 `has_internal_overlap`（`MemOverlap::Yes / TooHard / No`）内部内存重叠判定语义。
   - `torch/csrc/autograd/saved_variable.cpp`：Autograd 保存张量版本号校验（检测前向与反向之间的原地修改）。
4. **本人（及团队）对参考内容的修改与优化说明**：
   - 结合 InfiniTrain 现有 `TensorBuffer`、`DeviceGuard`、`Dispatcher` 与外部 `PrivateUse1` 后端 ABI，在 `infini_train/include/stride_utils.h`、`infini_train/src/stride_utils.cc`、`infini_train/include/tensor.h`、`infini_train/src/tensor.cc` 与 `infini_train/src/autograd/function.cc` 中独立重写实现。
   - 完整保留既有字节偏移构造函数与 `SetData()` 契约，确保 DDP/ZeRO `ParamAndGradBuffer` 与 Checkpoint 零回归；新增无锁原子计数诊断模块 `StrideFeedback`（`INFINITRAIN_STRIDE_FEEDBACK=1`）及全局回退对照开关（`INFINITRAIN_FORCE_CONTIGUOUS=1`）；在 `CopyFrom` 中补齐同存储重叠快照保护与轻量 Event 轮询同步。
5. **开源协议类型**：BSD-3-Clause
6. **其他需要补充说明的信息**：仅参考设计思想与算法语义，未复制任何 PyTorch 源码文件；独立实现代码遵循本仓库 Apache-2.0 许可证，与主仓完全兼容。

---

## 参考资源 2：FlashAttention-2 论文

1. **参考开源项目/资源名称**：FlashAttention-2（Tri Dao, 2023）
2. **参考资源链接**：https://arxiv.org/abs/2307.08691
3. **参考的具体内容（含具体位置）**：
   - 第 3.1–3.2 节（Algorithm 1 / Algorithm 2）：IO-aware 分块在线 Softmax（Online Softmax）前向计算（仅保存每行 `LSE` 而不物化 $O(T^2)$ 注意力分数矩阵），以及基于 $D_i = \sum_d dO_{i,d} O_{i,d}$ 预计算的重算分块反向传播。
4. **本人（及团队）对参考内容的修改与优化说明**：
   - 在 `infini_train/src/kernels/cuda/flash_attention.cu` 与 `infini_train/src/autograd/flash_attention.cc` 中独立实现，扩展支持 GQA/MQA、因果掩码、任意 `(B, H, T)` 外层步长（末维连续）、Packed QKV 布局、短序列单 Tile（`T <= 64`）快路径与融合 `RotaryFlashAttention`。
   - 针对国产加速器 HPCC（`warpSize=64`）与标准 NVIDIA CUDA（`warpSize=32`）编写可移植 `#if defined(__HPCC__)` Warp 规约封装，并统一通过 `DeviceType::kCUDA` + `Dispatcher::HasKernel` 门控，不修改 CPU 及外部 `PrivateUse1` 后端。
5. **开源协议类型**：学术论文（仅参考算法公式与分块思想）
6. **其他需要补充说明的信息**：未引入或复制 `Dao-AILab/flash-attention` 源代码；独立实现与主仓 Apache-2.0 许可证兼容。

---

## 参考资源 3：Online Softmax 论文与 CUDA 编程指南

1. **参考开源项目/资源名称**：Online normalizer calculation for softmax 论文 & NVIDIA CUDA Programming Guide
2. **参考资源链接**：
   - https://arxiv.org/abs/1805.02867
   - https://docs.nvidia.com/cuda/cuda-c-programming-guide/
3. **参考的具体内容（含具体位置）**：
   - 论文第 3 节（Algorithm 3）：单遍在线归约 Softmax 与 Log-Sum-Exp 数值稳定递推公式。
   - CUDA 编程指南 Warp Shuffle 原语（`__shfl_xor_sync` / `__shfl_down_sync`）与 128-bit 向量化访存（`uint4` / `float4`）规范。
4. **本人（及团队）对参考内容的修改与优化说明**：
   - 在 `infini_train/src/kernels/cuda/{cross_entropy,rmsnorm,layernorm,softmax}.cu` 中独立实现单遍在线 `CrossEntropy+LSE`、`ScaledMaskedSoftmax`、融合 `ResAddRMSNorm`/`ResAddLayerNorm` 及无 Bank Conflict 的 `8×8` Shared-Memory 转置拷贝，低精度（BF16/FP16）内部统一采用 FP32 累加保证数值稳定性。
5. **开源协议类型**：学术论文 / 公开技术文档
6. **其他需要补充说明的信息**：仅参考数学公式与硬件编程规范，未复制任何示例代码；代码遵循主仓 Apache-2.0 许可证。

---

## 参考资源 4：NVIDIA cuBLAS / cuBLASLt 官方文档

1. **参考开源项目/资源名称**：NVIDIA cuBLAS Library Documentation
2. **参考资源链接**：https://docs.nvidia.com/cuda/cublas/
3. **参考的具体内容（含具体位置）**：
   - `cublasGemmEx`、`cublasGemmStridedBatchedEx`、`cublasGemmBatchedEx` 与 `cublasLtMatmul` API 规格说明（转置标志 `OP_N/OP_T`、Leading Dimension 与 Batch Stride 语义）。
4. **本人（及团队）对参考内容的修改与优化说明**：
   - 在 `infini_train/include/stride_utils.h` 与 `infini_train/src/kernels/cuda/{matmul,linear}.cu` 中独立实现统一 BLAS 布局检查器（`InspectBlasMatrixLayout` / `InspectUniformBatchStride`），支持 2D/4D 非连续视图零拷贝直通 GEMM 与不可表达布局的自动回退。
   - 严格保持 FP32 精确计算（`CUBLAS_COMPUTE_32F`，禁止 TF32 降级）；新增 Split-K/M/N 自动调优与 `cuBLASLt` GEMM+Bias 融合。
5. **开源协议类型**：NVIDIA CUDA Toolkit EULA（系统标准 SDK API 调用）
6. **其他需要补充说明的信息**：未包含任何第三方库源码或二进制文件，仅通过标准 CMake `CUDA::cublas` / `CUDA::cublasLt` 链接系统库。

---

## 参考资源 5：InfiniTrain 官方基线仓库

1. **参考开源项目/资源名称**：`InfiniTensor/InfiniTrain`
2. **参考资源链接**：https://github.com/InfiniTensor/InfiniTrain（基线提交 `9df8a0c`）
3. **参考的具体内容（含具体位置）**：
   - 框架既有模块：`TensorBuffer`、`Dispatcher`、`autograd::{Function,FunctionCtx}`、`nn::parallel::{ProcessGroup,Work}`、`StreamCachingAllocator`、`CheckpointManager`、`ActivationRecompute` 及统一验证脚本 `scripts/{run_models_and_profile.bash,compare_loss.py,compare_tps.py,clang_tidy.py,iwyu.py}`。
4. **本人（及团队）对参考内容的修改与优化说明**：
   - 基于 `9df8a0c` 完成 Storage / Stride / View 解耦、5 组零拷贝 View 原语、9 类非连续算子适配、Phase 2 通用 CUDA 融合与 `Work::KeepAlive` 异步集合通信安全加固。
   - 全程未修改 `example/`、`third_party/` 与外部 `InfiniTrain-Backends` 仓库，确保 `-DUSE_CUDA=OFF` CPU 构建与原生 `PrivateUse1`（`maca`）后端 100% 向后兼容。
5. **开源协议类型**：Apache-2.0
6. **其他需要补充说明的信息**：本 PR 为向 `InfiniTensor/InfiniTrain` 主仓提交的竞赛贡献，完全遵循原仓库 Apache-2.0 许可证与代码质量门禁。
