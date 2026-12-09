# [2026秋季][T2-2-1] determine123 — InfiniTrain View / Stride / Transpose 期中初版 PR 正文

> **目标仓库**：`InfiniTensor/InfiniTrain`（基线 `master @ 9df8a0c`）  
> **正式 Fork 分支**：`determine123/InfiniTrain` @ `2026-fall-determine123-T2-2-1`（正式 PR #289 的源分支）
>
> **赛题编号**：`T2-2-1`（以选手官网“我的赛题”报名记录为准）
>
> **交付阶段定位**：期中阶段 PR；已包含 Tensor 元数据、零拷贝 View/Transpose/Slice、非连续算子保护、CUDA 算子级 `CUBLAS_OP_T`、`Expand`/梯度归约与 `StridedFeedback` 初版。模型级训练 Loss/TPS/显存及搬运 kernel 次数验证仍待完成，不声称端到端训练加速。
> **仓库隔离声明**：本 PR 与九齿开发赛道 `InfiniTensor/InfiniOps#1064` 完全隔离，互不改动。

---

## 一、设计文档（Design & Architecture）

### 1.1 Tensor 元数据与共享 Storage 机制（`tensor.h` / `tensor.cc`）
- 新增 `strides_` 字段与公共访问接口：`Strides()`、`StorageOffset()`（元素偏移）、`ByteOffset()`（字节偏移）及真实步长语义的 `IsContiguous()`（按行主序从尾维检查 `dim == 1 || stride == expected`）。
- 新增共享 `TensorBuffer` 构造器 `Tensor(const Tensor &, size_t byte_offset, dims, strides)`，在构造时严格校验 `dims.size() == strides.size()`、非负维度、以及最大可达字节偏移不越出底层 `TensorBuffer::Size()`，越界或非法 rank 分别显式抛出 `std::out_of_range` / `std::invalid_argument`。
- 实现与 PyTorch `computeViewStrides` 对齐的 `ComputeViewStrides()`：
  - 支持在非连续张量上**零拷贝合并/拆分局部连续子维度**（例如 `(2,3,4,5).Transpose(0,1)` 得到 `(3,2,4,5)` 步长 `(20,60,5,1)` 后调用 `View({3,2,20})` 零拷贝成功）；
  - 对跨不连续维度的非法 `View` 显式抛出 `std::runtime_error`；
  - `Reshape()` 优先尝试零拷贝 `View()`，仅在不兼容时回退 `Contiguous()->View()`。

### 1.2 零拷贝 `Transpose` / `Slice` 与真实 N-D `ContiguousForward`
- **零拷贝 `TransposeForward` / `TransposeBackward`**（CPU & CUDA）：改为 O(1) 交换 `dims_` 与 `strides_` 并共享底层 `TensorBuffer`（支持 2D/3D/4D、负维度、自转置、链式转置，越界维显式抛出 `std::out_of_range`）。
- **零拷贝 `SliceForward`**（CPU & CUDA）：按 `new_strides[i] = in_strides[i] * steps[i]` 与 `elem_offset += starts[i] * in_strides[i]` 生成共享底层 `TensorBuffer` 的非连续视图；负步长显式抛出 `std::invalid_argument`，越界显式抛出 `std::out_of_range`。
- **真实 N-D `ContiguousForward`**（CPU & CUDA）：实现任意维度非连续张量到行主序连续缓冲区的步长展开拷贝（支持 1/2/4/8B 数据类型）。
- **Autograd 与算子非连续安全守卫**：在 `AccumulateGrad::Backward`、`Tensor::CopyFrom`、`Tensor::To(Device)`、`Concat` / `Stack`、`SliceBackward`、CPU & CUDA `Elementwise` 与 `tests/common/test_utils.h` 补齐非连续张量连续化保护，避免底层线性假设导致静默错算。

### 1.3 CUDA 算子级 `Transpose -> Matmul` 零拷贝优化（`kernels/cuda/matmul.cu`）
- 将 `EnsureContiguous` 从 `autograd/matmul.cc` 下沉至后端（CPU 保持连续化以适配现有循环；CUDA 启用布局直传）。
- 在 `kernels/cuda/matmul.cu` 新增 `PrepareBlasMatrix()`，自动识别 2D、3D 及恒定 batch stride 的 4D 转置矩阵，在 `MatmulForward`、`MatmulBackwardInput`、`MatmulBackwardOther` 中**直接传递 `GemmTranspose::kTranspose` / `kNoTranspose` + `lda/ldb` + `batch_stride`** 给 cuBLAS / ixBLAS，跳过 `ContiguousForward` 显存分配与拷贝。
- 对无法以单一恒定 `batch_stride` 或主维表示的非 BLAS 步长（如 `[::2, ::2]` 切片、或跨 batch 维度交错转置的 4D 布局）自动安全回退 `EnsureContiguous`。
- 内置环境变量 `INFINI_TRAIN_DISABLE_ZERO_COPY_MATMUL=1` 用于同二进制 A/B 算子级对照。

### 1.4 国产卡 COREX 5.0.0 轻量构建支持（`USE_COREX=ON`，默认 `OFF`）
- 新增 `USE_COREX` 选项（默认 `OFF`，**零影响 NVIDIA `nvcc` 默认构建路径**），使用 COREX `clang++ -x ivcore --cuda-gpu-arch=ivcore11` 编译 CUDA 核，并补齐 `cub_compat.cuh`、`kernel_helper.cuh`、`common_cpu.h`、`gemm.cu`、`elementwise.cu`、`embedding.cu`、`gather.cu` 的轻量编译兼容。

---

## 二、PyTorch 行为对齐分析与未覆盖范围（Behavior Alignment & Scope）

| 能力类别 | 已对齐 PyTorch 2.10.0 行为 | 当前期中初版 PR 暂未覆盖 / 后续计划 |
|---|---|---|
| 元数据与零拷贝视图 | `Strides()`、`StorageOffset()`、`IsContiguous()`、`View()`（含局部连续合并）、`Reshape()`、`Transpose()`、`Slice()`（正步长）、`Expand`（`stride=0` 广播视图与反向梯度归约） | 共享 Storage 的优化器多步更新（Adam/SGD）仍需额外端到端测试 |
| 异常与边界契约 | 非法非连续 `View` 抛 `std::runtime_error`；负步长 `Slice` 抛 `std::invalid_argument`；越界 `Slice`/`Transpose`/strided 构造抛 `std::out_of_range` | 负步长切片（与 PyTorch 一致显式报错）；`torch.flip` 未在 InfiniTrain 暴露故黄金矩阵跳过该项 |
| 非连续算子直通 | CUDA `Matmul` 对 BLAS 兼容转置输入直传 `CUBLAS_OP_T`；`StridedFeedback` 提供统一回退开关与计数，并已接入 CUDA Matmul、CPU Elementwise | Feedback 尚未覆盖所有非连续算子入口；非连续 `Elementwise` 融合直读核仍未实现 |
| 端到端模型验证 | 新增 3 步多头注意力（MHA）前反向闭环单测（CPU 已通过） | `run_models_and_profile.bash` + `test_config`（如 Llama-3.2-1B BF16）端到端训练 Loss/TPS 对比与 `mcTracer`/`nsys` Profile（计划下一阶段补齐） |

---

## 三、测试验证与算子级 Profile 报告

### 3.1 验证版本与复现命令
- **纯 CPU 全量回归（GCC 13.3.0 / CMake 3.31.8 / PyTorch 2.10.0）**：
  ```bash
  cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=ON -DBUILD_TEST=ON
  cmake --build build-cpu -j$(nproc)
  ctest --test-dir build-cpu -L cpu --output-on-failure
  ```
- **国产 BI-V150（`ivcore11` / COREX 5.0.0 `clang++ 22.1.0`）CUDA 构建与测试**：
  ```bash
  export COREX_HOME=/usr/local/corex
  export PATH="${COREX_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${COREX_HOME}/lib64:${COREX_HOME}/lib:${LD_LIBRARY_PATH:-}"
  cmake -S . -B build_cuda -DCMAKE_BUILD_TYPE=Release \
    -DUSE_CUDA=ON -DUSE_COREX=ON -DCOREX_ARCH=ivcore11 \
    -DUSE_NCCL=OFF -DUSE_OMP=OFF -DBUILD_TEST=ON \
    -DCMAKE_C_COMPILER="${COREX_HOME}/bin/clang" \
    -DCMAKE_CXX_COMPILER="${COREX_HOME}/bin/clang++" \
    -DCUDAToolkit_ROOT="${COREX_HOME}"
  cmake --build build_cuda --target test_tensor_cpu test_tensor_cuda test_autograd_cuda -j$(nproc)
  ```

### 3.2 单元测试与 PyTorch 2.10.0 黄金对拍汇总（含精确 commit 与跳过项说明）

| 测试套件 | 运行平台 | 验证 Commit | 通过 / 跳过 | 备注与跳过项说明 |
|---|---|---|---:|---|
| `ctest -L cpu` 全量 | CPU（GitHub Fork Actions） | `7f82bbf` | **321 / 321 PASS** | Fork 自检工作流 `CPU Verify (train1)` run `48216084031`；不是上游 PR 工作流结果 |
| `CPU/ViewStrideTranspose*`（含 MHA、Expand 和 Feedback 测试） | CPU（GitHub Fork Actions） | `7f82bbf` | **8 / 8 PASS** | PyTorch 黄金矩阵 20 组中 `neg_stride_flip_2d` 因无 `torch.flip` API 明确跳过，其余 **19 / 19 组**前向/反向/元数据对照通过 |
| `CUDA/ViewStrideTranspose*`（PyTorch 黄金对拍） | BI-V150 (`ivcore11`) | `0f192f8` | **7 / 7 PASS**（1 Skipped） | 冷启单独运行 `28 ms`（预热后 `6 ms`）；**19 / 19 组**黄金用例全绿；*注：`711eb2b` 新增的 MHA 闭环测试与 `4f44dd0` 的 2 处头文件清理尚未在 BI-V150 CUDA 上重跑复验* |
| `test_tensor_cuda` 全量 | BI-V150 (`ivcore11`) | `0f192f8` | **26 / 26 PASS**（2 Skipped） | 跳过单卡多设备拷贝 `CopiesAcrossAcceleratorDevices` 与 `ViewStrideTransposeBench` |
| `test_autograd_cuda` (`*Transform*:*Matmul*:*Slice*`) | BI-V150 (`ivcore11`) | `0f192f8` | **20 / 20 PASS**（0 Skipped） | `29 ms`，覆盖 Transform/Slice/Matmul 前反向回归 |
| Fork GitHub Actions：Format / IWYU / clang-tidy | Linux CPU | `7f82bbf` | **3 / 3 PASS** | Runs `48216089937` / `48216089840` / `48216089641`。上游 PR #289 对应工作流仍为 `action_required`，尚未实际运行 |
| `clang-format-16 --dry-run --Werror` | Linux CPU | `711eb2b` | **28 / 28 PASS** | 覆盖当时的 27 个改动 C++/CUDA 文件；最新头文件修整另由 `7f82bbf` Fork Format Check 覆盖 |

### 3.3 BI-V150 **算子级微基准** A/B Profile（非模型级端到端收益）
> **严格口径声明**：下表均为单算子微基准（`test_view_stride_transpose_bench.cc`，30 次迭代 + 5 次 warmup，同二进制切换 `INFINI_TRAIN_DISABLE_ZERO_COPY_MATMUL=1` vs `0`）在 BI-V150（`0f192f8`）上的**算子级实测数据**，**不代表端到端大模型训练吞吐收益**；端到端模型级收益待下一阶段以 `run_models_and_profile.bash`（Llama-3.2-1B BF16）实测后单独报告。

| 算子微基准场景 | `Contiguous-Copy` P50 | `Zero-Copy CUBLAS_OP_T` P50 | 算子级加速比 | 算子吞吐 (TFLOP/s) | 省去的临时拷贝显存 |
|---|---:|---:|---:|---:|---:|
| 2D `A(2048,2048)^T @ B(2048,2048)` | 1.0916 ms | **0.7709 ms** | **1.416×** | 15.74 → **22.29** | 16 MiB → **0 B** |
| 3D Batched `Q(16,512,64) @ K^T` | 0.2268 ms | **0.1302 ms** | **1.742×** | 2.37 → **4.12** | 2 MiB → **0 B** |
| 4D Attention `Q(4,16,512,64) @ K^T` | 0.5868 ms | **0.2726 ms** | **2.152×** | 3.66 → **7.88** | 8 MiB → **0 B** |
| 4D Attention Fwd+Bwd `(4,16,256,64)` | 0.7451 ms | **0.4581 ms** | **1.626×** | — | 前反向零拷贝 |
| 64 MiB `Transpose(0,1)` vs `Contiguous()` | 1.467 ms (91.5 GB/s) | **0.00285 ms (2.85 µs)** | **514×** | — | 64 MiB → **0 B** |

---

## 四、期中后至最终验收的后续计划（Roadmap）
详见 [ACCEPTANCE_CHECKLIST_InfiniTrain.md](./ACCEPTANCE_CHECKLIST_InfiniTrain.md)。下一阶段待补：
1. 共享 Storage + Adam/SGD 多步更新的梯度与参数对拍；
2. 按官方 `test_config` / `run_models_and_profile.bash` 运行 Llama-3.2-1B BF16，报告 Loss、TPS 与峰值显存；
3. 用 `nsys` / `mcTracer` 对比 Slice/Transpose/Contiguous 数据搬运 kernel 调用次数；
4. 在目标 GPU 上复验当前正式 PR HEAD 的新增 `Expand`、`StridedFeedback` 与 MHA 测试。当前 BI-V150 结果来自较早 commit `0f192f8`，不能代表最新 PR HEAD 的设备端验证。

---

## 五、合规附件与 AI 辅助披露
- 随本 PR 一并提交训练系统赛道专属的署名 [`HONOR_CODE.md`](./HONOR_CODE.md) 与 [`REFERENCE.md`](./REFERENCE.md)；
- 部分代码重构、黄金测试脚手架与文档整理在 AI 编码助手（Antigravity / Gemini）辅助下完成；所有架构设计边界确认、PyTorch 2.10.0 对拍、CPU/BI-V150 实机验证、算子级 Profile 复核与最终代码审查提交均由本人（李天明 / `determine123`）主导并承担全部责任。

