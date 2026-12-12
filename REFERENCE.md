# 参考资源说明（REFERENCE.md）

> **项目**：2026 秋季启元人工智能大赛 · 训练系统赛道 · InfiniTrain View / Stride / Transpose 功能开发  
> **参赛选手**：李天明（GitHub: `determine123`；*若为团队参赛，提交正式 PR 前请补齐所有成员姓名*）  
> **说明**：本文件与本赛道专属 [`HONOR_CODE.md`](./HONOR_CODE.md) 一同作为 InfiniTrain PR 附件提交，已如实列出全部参考开源项目、参考语义框架、工具链与 AI 辅助情况；`情况1` 不适用已移除。

---

## AI 辅助工程说明
- 在本赛题开发与验证过程中，使用 AI 编码助手（Antigravity / Gemini）辅助完成部分 C++/CUDA 代码草拟、PyTorch 黄金测试脚本与 C++ GTest 脚手架生成、构建问题排查及技术文档整理。
- 全部设计边界决策、代码人工审查与整理、PyTorch 2.10.0 黄金对拍验收、CPU / BI-V150 / NVIDIA RTX 5090 & RTX 4090 实机测试复核、算子级与模型级 A/B 及 `nsys` Profile 核验与最终 PR 提交均由本人（李天明 / `determine123`）主导并承担全部责任，不存在未经人工设计与审查直接提交的生成代码。

---

## 情况2：有参考外部开源代码及相关资源

### 参考资源 1
1. **参考开源项目 / 资源名称**：InfiniTrain（赛题基础代码仓库）
2. **参考资源链接**：https://github.com/InfiniTensor/InfiniTrain （基线 commit `9df8a0c`）
3. **参考的具体内容**：
   - `infini_train/include/tensor.h` 与 `infini_train/src/tensor.cc`：原有 `TensorBuffer`、`Tensor` 元数据定义、`View` / `CopyFrom` / `To` 接口；
   - `infini_train/src/autograd/{no_op,transform,matmul,accumulate}.cc` 与 `infini_train/src/kernels/{cpu,cuda}/{no_op,transform,slice,matmul,elementwise}.*`：原有 Autograd 节点调度、Dispatcher 注册与 cuBLAS GEMM 封装（`kernels/cuda/common/gemm.cu`）；
   - `tests/common/test_utils.h` 与 `tests/tensor/CMakeLists.txt`：设备无关参数化单测框架（`INFINI_TRAIN_REGISTER_TEST`）与断言工具；
   - `.clang-format`、`.github/workflows/{format-check,clang-tidy,iwyu}.yaml`：上游代码风格与静态检查规范。
4. **本人对参考内容的修改与优化说明**：
   - 在 `Tensor` 中引入完整步长与存储偏移模型（`strides_`、`Strides()`、`StorageOffset()`、`ByteOffset()`、真实 `IsContiguous()`、`ComputeViewStrides()`、`View()`、`Reshape()` 与越界/非法步长显式异常）；
   - 将 CPU & CUDA 的 `TransposeForward/Backward` 与 `SliceForward` 改造为共享 `TensorBuffer` 的 O(1) 零拷贝视图，并实现任意 N-D CPU & CUDA `ContiguousForward`；
   - 在 `AccumulateGrad`、`CopyFrom`、`Tensor::To`、`Concat`/`Stack`、`SliceBackward`、CPU & CUDA `Elementwise` 与 `test_utils.h` 补齐非连续张量安全守卫；
   - 在 `kernels/cuda/matmul.cu` 实现 `PrepareBlasMatrix()`，使 2D/3D/恒定 batch stride 4D 转置输入在前向与双反向 GEMM 中直接传递 `CUBLAS_OP_T` + `lda/ldb` + `batch_stride`（零拷贝），并提供 `INFINI_TRAIN_DISABLE_ZERO_COPY_MATMUL` A/B 开关；
   - 新增 3 份参数化测试与算子级微基准文件（`test_view_stride_transpose.cc`、`test_view_stride_transpose_golden.cc`、`test_view_stride_transpose_bench.cc` + `pytorch_golden_data.h`），并新增可选 `USE_COREX=ON`（默认 `OFF`）支持国产天数智芯 BI-V150 构建验证。
5. **开源协议类型**：MIT License（仓库根目录 `LICENSE` 文件声明 `MIT License, Copyright (c) 2025 InfiniTensor`）。
6. **其他补充说明**：本 PR 未复制或引用 `InfiniTensor/InfiniTrain` 其他参赛选手的公开 PR 代码。

### 参考资源 2
1. **参考开源项目 / 资源名称**：PyTorch（`torch==2.10.0`）
2. **参考资源链接**：https://github.com/pytorch/pytorch
3. **参考的具体内容**：
   - 公开 Tensor View / Stride / Storage Offset / Contiguous 语义规范（`computeStride` / `view` 局部连续合并规则、`reshape` 拷贝回退语义、`transpose` 步长交换、切片步长与负步长报错契约）；
   - 使用运行时 `torch==2.10.0`（通过本地脚本 `pytorch_reference_matrix.py`）生成 20 组前向+反向与 3 组异常黄金参考数据（`pytorch_golden_matrix.json`），其中 19 组导出至 `tests/tensor/pytorch_golden_data.h` 作为 C++ GTest 数值与元数据对照基准（`neg_stride_flip_2d` 因 InfiniTrain 未暴露 `torch.flip` 而跳过）。
4. **本人对参考内容的修改与优化说明**：
   - 未复制 PyTorch C++/ATen 源码；依据公开的步长合并数学语义在 `InfiniTrain` 中独立实现 `ComputeViewStrides()` 与全部 CPU/CUDA 核，并通过自动化 GTest 验证 19 组用例的前向值、反向梯度、`Dims`/`Strides`/`StorageOffset`/`IsContiguous`/`same_storage` 均与 PyTorch 2.10.0 一致。
5. **开源协议类型**：BSD-3-Clause License（PyTorch 官方 `LICENSE`）。
6. **其他补充说明**：无。

### 参考资源 3
1. **参考开源项目 / 资源名称**：Iluvatar COREX SDK（`COREX 5.0.0` / `clang++ 22.1.0` / `ixBLAS`）
2. **参考资源链接**：国产天数智芯天垓 BI-V150（`ivcore11`）模力方舟实例预装工具链（`/usr/local/corex-5.0.0`）
3. **参考的具体内容**：
   - 仅作为国产 GPU 编译与运行时工具链（`clang++ -x ivcore --cuda-gpu-arch=ivcore11`、`libcudart.so`、`libcublas.so`）用于在 BI-V150 上验证 InfiniTrain CUDA 后端与算子级 A/B Profile。
4. **本人对参考内容的修改与优化说明**：
   - 在 `CMakeLists.txt` 增加默认关闭的 `USE_COREX=OFF` 选项，并在 7 个头文件/CUDA 核中增加 `#if defined(USE_COREX) || defined(__ILUVATAR__)` 轻量编译兼容（`cub/version.cuh` 条件包含、`ixblasGemmEx` `CUDA_R_32F`、`__half`/`__ix_bfloat16` 经 `float` 桥接、`Tanh`、`WarpMask`、跳过 `ivcore11` 无硬件 FP64 `atomicAdd` 路径），完全不影响 NVIDIA `nvcc` 构建。
5. **开源协议类型**：商业/平台预装 SDK（仅作为编译器与运行时链接库调用，未拷贝其任何源码或头文件进入仓库）。
6. **其他补充说明**：无。

### 参考资源 4
1. **参考开源项目 / 资源名称**：GPT-2 (`karpathy/llmc-starter-pack`)、Llama-3.2-1B (`unsloth/Llama-3.2-1B`) 与 TinyShakespeare 公开评测数据及 NVIDIA CUDA 12.8 / Nsight Systems 工具链
2. **参考资源链接**：https://huggingface.co/datasets/karpathy/llmc-starter-pack 、https://huggingface.co/unsloth/Llama-3.2-1B
3. **参考的具体内容**：
   - 仅作为端到端训练回归（B6/B7/B8）测试权重、分词语料及硬件 Profiler（`nsys stats`）测量对象使用，通过 InfiniTrain 仓库既有 `scripts/assets/prepare_llama3_assets.py` 转换为 LLMC FP32 二进制进行实机评测。
4. **本人对参考内容的修改与优化说明**：
   - 未向代码库引入任何模型权重大文件或第三方实现代码；全部端到端 A/B 实验、显存峰值统计及 `nsys` Kernel 分析均基于上述公开基准数据独立复现完成。
5. **开源协议类型**：CC0 / MIT / Llama 3.2 Community License（仅作为本地验证集输入，不随 PR 分发权重）。
6. **其他补充说明**：无。

---

## 签署

本 `REFERENCE.md` 由本人如实填写，所列参考资源信息完整、准确。

参赛选手姓名：李天明（*若为团队参赛，提交正式 PR 前请补齐所有成员姓名*）

日期：2026 年 12 月 09 日

