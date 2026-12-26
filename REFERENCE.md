# 参考资源说明（REFERENCE.md）

赛道：训练系统赛道 · 赛题：InfiniTrain View / Stride / Transpose 功能开发（T2-2-1）
提交者：`Hai-Story`

本文件按照《2026 秋季启元人工智能大赛诚信守则（HONOR_CODE.md）》第二条“情况 2”填写，真实、完整地披露本 PR 开发过程中参考的外部开源项目、官方文档、数值基准及辅助工具。全部新增实现代码均基于 InfiniTrain 既有架构独立设计与编写，未复制第三方源码或任何其他参赛者的代码。

---

## 参考资源 1：PyTorch 设计文档与分层架构思路

1. **参考开源项目/资源名称**：PyTorch（`pytorch/pytorch`）及官方文档
2. **参考资源链接**：
   - https://docs.pytorch.org/docs/stable/tensor_view.html
   - https://docs.pytorch.org/docs/stable/tensors.html
   - https://docs.pytorch.org/docs/stable/generated/torch.as_strided.html
   - https://github.com/pytorch/pytorch/blob/main/c10/core/TensorImpl.h
   - https://github.com/pytorch/pytorch/blob/main/c10/core/StorageImpl.h
3. **参考的具体内容**：仅参考语义规范与模块分层思路，未复制实现代码：
   - 物理存储（Storage）与逻辑视图元数据（sizes、strides、storage_offset）解耦；
   - `is_contiguous()` 忽略 size 为 1 的维度；`view` 布局不兼容时报错、`reshape` 必要时允许拷贝；
   - 版本计数（version counter）检测保存张量前向到反向间的原地修改语义。
4. **本人对参考内容的修改与优化说明**：
   - 结合 InfiniTrain 既有 `TensorBuffer` 设计，独立实现 `infini_train/src/view_geometry.h` 四类强类型偏移（`ByteOffset`、`StorageElementOffset`、`RelativeElementOffset`、`LogicalElementOffset`）；
   - 独立设计面向 DDP/ZeRO 扁平参数桶的连续限定 `ForkVersionDomain`（`infini_train/src/tensor_layout.cc`），实现根缓冲与子桶双向失效而不误伤兄弟桶；
   - 独立实现按输出槽 `MarkOutputRebound` 与视图父绑定校验，拦截 `SetData` 重绑后的错误反向写入。
5. **开源协议类型**：BSD-3-Clause
6. **其他补充说明**：上述链接均源自赛题文档“参考链接”章节。

---

## 参考资源 2：PyTorch 运行时（离线数值对照基准）

1. **参考开源项目/资源名称**：PyTorch `2.8.0`（离线参考常量生成环境为 `PyTorch 2.8.0+cpu`，详见 `tests/tensor/parity/stride_pytorch_reference.inc` 首行注释）
2. **参考资源链接**：https://pytorch.org/
3. **参考的具体内容**：仅在离线脚本 `scripts/generate_stride_reference.py` 中作为黑盒参考运行时，生成 `tests/tensor/parity/stride_pytorch_reference.inc` 的前向/反向/多步数值对照常量。
4. **本人对参考内容的修改与优化说明**：自行编写生成脚本、多步对照用例与误差统计口径，涵盖非连续一元/二元算子、广播 `Expand`、Linear/Matmul/BMM 与归一化算子。
5. **开源协议类型**：BSD-3-Clause
6. **其他补充说明**：主训练仓库运行时不依赖 PyTorch。

---

## 参考资源 3：NVIDIA CUDA、cuBLAS 与 CUB 官方文档

1. **参考开源项目/资源名称**：NVIDIA CUDA Toolkit、cuBLAS、CCCL/CUB 文档
2. **参考资源链接**：
   - https://docs.nvidia.com/cuda/
   - https://docs.nvidia.com/cuda/cublas/
   - https://nvidia.github.io/cccl/cub/
3. **参考的具体内容**：标准 API 与硬件特性规范：`cublasGemmEx`、`cublasGemmStridedBatchedEx`、`cublasGemmBatchedEx`、`cudaMemPoolSetAttribute`、`cub::BlockReduce`、`cub::DeviceRadixSort` 以及 `__grid_constant__` 修饰符。
4. **本人对参考内容的修改与优化说明**：
   - 实现统一矩阵布局解析器与 `UseGroupedGemmHostLoop` 阈值路由；
   - 以 `INFINITRAIN_GRID_CONSTANT` 宏封装 14 个 `.cu` 文件中的 41 处修饰符，并保持 CUDA 归约零 32-lane 硬编码，降低 `cu-bridge` / 非 NVCC 编译器的移植风险（指定国产平台实机验证待后续阶段补测）；
   - 将默认内存池释放阈值改造为环境变量可控且非致命降级。
5. **开源协议类型**：NVIDIA CUDA Toolkit EULA / CCCL Apache-2.0（仅调用官方 SDK 接口，未内嵌源码）
6. **其他补充说明**：无。

---

## 参考资源 4：InfiniTrain 上游基线与 InfiniTrain-Backends 接口核对

1. **参考开源项目/资源名称**：`InfiniTensor/InfiniTrain` 与 `InfiniTensor/InfiniTrain-Backends`
2. **参考资源链接**：
   - https://github.com/InfiniTensor/InfiniTrain（基线提交 `9df8a0c`）
   - https://github.com/InfiniTensor/InfiniTrain-Backends（仅只读核对接口，核对提交 `4ef053d`）
3. **参考的具体内容**：
   - 继承上游 `Tensor`、`Dispatcher`、`autograd::Function`、Transformer、并行通信与统一测试脚本；
   - 只读核对 `backends/maca/src/kernels/*` 的内核注册签名及 `backends/maca/src/kernels/common/gemm.cc` 对 `GemmParams::{A, B, C}` 的依赖。
4. **本人对参考内容的修改与优化说明**：
   - 完整保持 `GemmParams::{A, B, C}` 与 `#include "infini_train/include/device.h"` 上游 ABI，并在 `tests/backend/test_privateuse1_backend.cc` 中新增 103 项官方 MACA 注册签名镜像校验测试；
   - 独立设计 `KernelCapabilities` 与 `kPrivateUse1` L0/L1/L2 三级渐进兼容机制，全程零修改 `InfiniTrain-Backends` 代码。
5. **开源协议类型**：InfiniTrain 与 InfiniTrain-Backends 均采用 MIT License
6. **其他补充说明**：本 PR 严格遵循赛题要求，不修改 `InfiniTrain-Backends` 或 `scripts/run_models_and_profile.bash`。

---

## 参考资源 5：AI 编程辅助工具披露

1. **参考开源项目/资源名称**：AI 编程辅助工具（大语言模型编程助手）
2. **参考资源链接**：不适用（商业/云端辅助开发工具）
3. **参考的具体内容（使用范围）**：
   - 辅助源码检索与跨文件依赖分析；
   - 辅助部分步长算子样板代码、单元测试用例草拟、静态门禁（`clang-format-16` / `clang-tidy-18` / `IWYU`）诊断排查与技术文档整理。
4. **本人对参考内容的修改与优化说明（人工主导设计、审查与取舍）**：
   - **核心架构决策由参赛者主导**：
   - **范围裁剪与可合入性审查**：
5. **开源协议类型**：不适用
