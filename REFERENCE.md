# 参考资源说明（REFERENCE.md）

> **适用赛题**：2026 秋季启元人工智能大赛 — 训练系统赛道 题目 1（`InfiniTrain View / Stride / Transpose 功能开发`）
> **参赛队伍**：`eueueq`（徐政中、陈天钦、李轩）
> **对应版本**：基线 `9df8a0ce`、受测源码 `46ed42d3`、文档记录 `5f88ed24`

本次提交严格遵循赛事《诚信守则》要求，如实披露开发与对照测试过程中参考的全部外部开源项目与官方技术文档。除下述明确列出的语义与接口设计参考外，所有 C++ / CUDA 源码、布局校验、分发与 Feedback 机制、算子内核及测试用例均为本团队针对 `InfiniTrain` 独立设计与实现。

---

## 参考资源 1：PyTorch（Tensor Views / `TensorImpl` / `StorageImpl` / Autograd 语义）

1. **参考开源项目 / 资源名称**：PyTorch 官方文档与核心架构设计参考（赛题文档附参考链接）
2. **参考资源链接**：
   - https://docs.pytorch.org/docs/stable/tensor_view.html
   - https://docs.pytorch.org/docs/stable/tensors.html
   - https://github.com/pytorch/pytorch/blob/main/c10/core/TensorImpl.h
   - https://github.com/pytorch/pytorch/blob/main/c10/core/StorageImpl.h
3. **参考的具体内容**：
   - 参考 `TensorImpl` / `StorageImpl` 将底层内存分配与逻辑尺寸、步长、元素偏移解耦的分层思路；
   - 参考 PyTorch Tensor View 语义约定：`slice` / `narrow` / `transpose` / `permute` / `expand` / `split` / `chunk` 的零拷贝共享规则、`view` 与 `reshape` 的连续段合并与复制边界、广播零步长只读约束，以及保存张量版本号检测与 `autograd` 视图反向语义；
   - 使用 PyTorch `2.10.0a0` 作为外部数值对照基线，核验 CPU/CUDA 逐元素、广播、切片与 QKV 分区的前反向输出一致性。
4. **本团队在参考基础上的独立开发、修改与优化说明**：
   - 结合 `InfiniTrain` 现有 `Tensor` / `TensorBuffer` / `Dispatcher` / `Function` 架构，独立实现 `TensorBuffer` 借用与版本控制、CUDA 默认流延迟事件跟踪、`TensorAccess` / `LayoutRead` 作用域访问控制；
   - 独立实现无重叠布局证明、视图 `Reshape` 连续段推导、线程级 `LayoutPlan` / `LayoutGuard` / `Feedback` 结构化记录与双模式回退开关；
   - 独立实现 CPU/CUDA 非连续逐元素、双侧广播归约、Cast/Fill、`MatrixPlan`（Eigen / cuBLAS 转置标志、Leading Dimension 与批步长推导）、稳定方差 LayerNorm、CUDA 切片分区与 QKV 梯度合并核（`SliceMergeKernel` / `QkvMergeKernel`）以及序列并行/上下文并行边界适配。
5. **开源协议类型**：BSD-3-Clause
6. **其他补充说明**：未直接复制 PyTorch 源码文件；仅借鉴公开设计理念并将其作为数值正确性验证参照。

---

## 参考资源 2：NVIDIA CUDA / cuBLAS / CUB / NCCL 官方文档

1. **参考开源项目 / 资源名称**：NVIDIA CUDA Toolkit（`cuBLAS`、`CUB`、`NCCL`）
2. **参考资源链接**：
   - https://docs.nvidia.com/cuda/cublas/
   - https://nvidia.github.io/cccl/cub/
   - https://docs.nvidia.com/deeplearning/nccl/
3. **参考的具体内容**：
   - 参考 `cublasGemmEx` / `cublasGemmStridedBatchedEx` 的列主序转置标志、Leading Dimension 与批步长参数约定，用于 `infini_train/src/matrix_layout.cc` 及 `infini_train/src/kernels/cuda/{linear,matmul}.cu`；
   - 调用项目既有的 CUB `BlockReduce` 原语实现 `infini_train/src/kernels/cuda/layernorm.cu` 的高精度块内归约；
   - 依据 NCCL 版本宏补充 `infini_train/src/core/ccl/cuda/nccl_impl.{h,cc}` 的显式头文件依赖与版本条件编译保护。
4. **本团队在参考基础上的独立开发、修改与优化说明**：
   - 独立编写 `MatrixPlan` 行/批前缀步长合并检查、受影响操作数局部物化策略，以及 CUDA 非连续 `Elementwise`、`Cast`、`Fill`、`LayerNorm` 和布局拷贝与切片合并核函数（`infini_train/src/kernels/cuda/layout_copy.cu`）。
5. **开源协议类型**：NVIDIA CUDA EULA / Apache-2.0 with LLVM Exception（CUB/CCCL）/ BSD-3-Clause（NCCL）
6. **其他补充说明**：均通过项目已有构建依赖和标准公开 API 调用。

---

## 参考资源 3：InfiniTrain 上游主仓库

1. **参考开源项目 / 资源名称**：`InfiniTensor/InfiniTrain`（本赛题上游基线仓库）
2. **参考资源链接**：https://github.com/InfiniTensor/InfiniTrain （基线提交 `9df8a0ce764ca5976d24911c77b763a3a8004c87`）
3. **参考的具体内容**：沿用上游已有框架骨架、模型实现（GPT-2、Llama 3、Qwen3、Mixtral）、并行策略与统一测试脚本 `scripts/test_config.json` / `scripts/run_models_and_profile.bash`。
4. **本团队在参考基础上的独立开发、修改与优化说明**：在基线 `9df8a0ce` 之上完成全部 Tensor View / Stride 核心机制、算子适配、分布式边界修复、测试用例与技术报告（`9df8a0ce..46ed42d3` 源码提交与 `5f88ed24` 报告记录）。
5. **开源协议类型**：MIT
6. **其他补充说明**：严格遵守仓库代码格式与静态分析检查要求。
