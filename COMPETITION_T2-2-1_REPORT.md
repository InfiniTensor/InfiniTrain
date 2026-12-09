# [2026秋季][T2-2-1] determine123 — InfiniTrain View / Stride / Transpose PR 技术与实测报告

> **目标仓库**：`InfiniTensor/InfiniTrain`（基线 `master @ 9df8a0c`）  
> **正式 Fork 分支**：`determine123/InfiniTrain` @ `2026-fall-determine123-T2-2-1`（正式 PR `#289` 源分支）  
> **赛题编号**：`T2-2-1`（以选手官网“我的赛题”报名记录为准）  
> **交付阶段定位**：截至 `2ab2225` 后续实测，已完成 Tensor 元数据、零拷贝 View/Transpose/Slice/Expand、`SGD`/`Adam` 共享 Storage 多步更新、全链路 `StridedFeedback` 开关与日志、CUDA `CUBLAS_OP_T` 算子加速、以及 BI-V150 上 **12 层 GPT-2 124M（FP32 & BF16）端到端 10 步训练 A/B 对照实测**。基于官方 `/data1/shared` 权重的 `Llama-3.2-1B` + `run_models_and_profile.bash` + `mcTracer`/`nsys` 硬件 trace 仍单列为后续平台收口项，保持严格实测边界，不混同替代。  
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

### 1.2 零拷贝 `Transpose` / `Slice` / `Expand` 与真实 N-D `ContiguousForward`
- **零拷贝 `TransposeForward` / `TransposeBackward`**（CPU & CUDA）：改为 O(1) 交换 `dims_` 与 `strides_` 并共享底层 `TensorBuffer`（支持 2D/3D/4D、负维度、自转置、链式转置，越界维显式抛出 `std::out_of_range`）。
- **零拷贝 `SliceForward`**（CPU & CUDA）：按 `new_strides[i] = in_strides[i] * steps[i]` 与 `elem_offset += starts[i] * in_strides[i]` 生成共享底层 `TensorBuffer` 的非连续视图；负步长显式抛出 `std::invalid_argument`，越界显式抛出 `std::out_of_range`。
- **零拷贝 `Expand` 与 `ExpandBackward`**（CPU & CUDA）：支持尾部对齐广播（`stride=0` 共享底层存储）及前导增维；反向沿被广播及新增维执行精确 Sum 归约，支持多处消费共享 Storage 时的正确梯度累加。
- **真实 N-D `ContiguousForward`**（CPU & CUDA）：实现任意维度非连续张量到行主序连续缓冲区的步长展开拷贝（支持 1/2/4/8B 数据类型及 `stride=0` 广播读）。
- **Autograd 与算子非连续安全守卫**：在 `AccumulateGrad::Backward`、`Tensor::CopyFrom`、`Tensor::To(Device)`、`Concat` / `Stack`、`SliceBackward`、CPU & CUDA `Elementwise` 与 `tests/common/test_utils.h` 补齐非连续张量连续化保护，避免底层线性假设导致静默错算。

### 1.3 CUDA 算子级 `Transpose -> Matmul` 零拷贝优化与 `StridedFeedback`（`kernels/cuda/matmul.cu`, `utils/strided_feedback.*`）
- 将 `EnsureContiguous` 从 `autograd/matmul.cc` 下沉至后端（CPU 保持连续化；CUDA 启用布局直传）。
- 在 `kernels/cuda/matmul.cu` 新增 `PrepareBlasMatrix()`，自动识别 2D、3D 及恒定 batch stride 的 4D 转置矩阵，在 `MatmulForward`、`MatmulBackwardInput`、`MatmulBackwardOther` 中**直接传递 `GemmTranspose::kTranspose` / `kNoTranspose` + `lda/ldb` + `batch_stride`** 给 cuBLAS / ixBLAS，跳过 `ContiguousForward` 显存分配与拷贝；对非 BLAS 步长安全回退 `EnsureContiguous`。
- 新增 `utils::StridedFeedback` 单例并接入 **CUDA `Slice` / `Transpose` / `Matmul` / `Elementwise` 与 CPU `Elementwise`**：
  - `INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK=1`：全局一键回退至原始连续拷贝路径，用于严格同二进制 A/B 对照与故障隔离；
  - `INFINI_TRAIN_STRIDED_FEEDBACK_LOG=1|summary`：实时统计零拷贝命中次数、回退次数、原因（如 `non_blas_batch_stride`、`elementwise_non_contiguous`）及形状步长快照。

### 1.4 国产卡 COREX 5.0.0 轻量构建支持（`USE_COREX=ON`，默认 `OFF`）
- 新增 `USE_COREX` 选项（默认 `OFF`，**零影响 NVIDIA `nvcc` 默认构建路径**），使用 COREX `clang++ -x ivcore --cuda-gpu-arch=ivcore11` 编译 CUDA 核，支持国产 BI-V150 原生构建运行。

---

## 二、PyTorch 行为对齐分析与未覆盖范围（Behavior Alignment & Scope）

| 能力类别 | 已对齐 PyTorch 2.10.0 行为 | 当前范围说明 / 后续计划 |
|---|---|---|
| 元数据与零拷贝视图 | `Strides()`、`StorageOffset()`、`IsContiguous()`、`View()`（含局部连续合并）、`Reshape()`、`Transpose()`、`Slice()`（正步长）、`Expand`（`stride=0` 广播视图与反向梯度归约）、`SGD`/`Adam` 共享 Storage 多步更新 | 无明显语义缺口 |
| 异常与边界契约 | 非法非连续 `View` 抛 `std::runtime_error`；负步长 `Slice` / 非法 `Expand` 抛 `std::invalid_argument`；越界 `Slice`/`Transpose`/strided 构造抛 `std::out_of_range` | 负步长切片（与 PyTorch 一致显式报错）；`torch.flip` 未在 InfiniTrain 暴露故黄金矩阵跳过该项 |
| 非连续算子直通 | CUDA `Matmul` 对 BLAS 兼容转置输入直传 `CUBLAS_OP_T`；`StridedFeedback` 全局一键回退与计数日志已统一接入 CUDA `Slice` / `Transpose` / `Matmul` / `Elementwise` 与 CPU `Elementwise` | 非连续 `Elementwise` 融合直读核仍未实现（当前经由 `StridedFeedback` 显式计数并安全回退 `ContiguousForward`） |
| 端到端模型验证 | 3 步 MHA 闭环单测与 `SGD`/`Adam` 共享 Storage 多步更新在 **CPU + BI-V150 CUDA** 全通过；BI-V150 上已完成 **GPT-2 `d12` (124M) FP32 & BF16 10 步训练 A/B 对照**（稳态加速 **1.193× / 1.245×**，峰值显存 **-108 MB / -54 MB**，View/Slice/Transpose 搬运 **-100%**） | 官方 `run_models_and_profile.bash` + `/data1/shared` 权重（`Llama-3.2-1B BF16`）多配置套件与 `mcTracer`/`nsys` 硬件 profiler 采集（待接入带共享权重评测机） |

---

## 三、测试验证与性能实测报告

### 3.1 验证版本与复现命令
- **纯 CPU 全量回归（GCC 13.3.0 / CMake 3.31.8 / PyTorch 2.10.0）**：
  ```bash
  cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=ON -DBUILD_TEST=ON
  cmake --build build-cpu -j$(nproc)
  ctest --test-dir build-cpu -L cpu --output-on-failure
  ```
- **国产 BI-V150（`ivcore11` / COREX 5.0.0 `clang++ 22.1.0`）CUDA 构建、测试与端到端 A/B**：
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
  cmake --build build_cuda --target test_tensor_cuda test_autograd_cuda gpt2 -j$(nproc)
  ```

### 3.2 单元测试与 PyTorch 2.10.0 黄金对拍汇总（最新 HEAD `2ab2225` 双端验证）

| 测试套件 | 运行平台 | 验证 Commit | 通过 / 跳过 | 备注与原始日志 |
|---|---|---|---:|---|
| `ctest -L cpu` 全量 | CPU（GitHub Fork Actions） | `2ab2225` | **322 / 322 PASS** | Fork 工作流 `CPU Verify (train1)` run `48233142801`（含新增 `SharedStorageAndExpandOptimizerUpdate` SGD/Adam 多步更新）；不是上游 PR 工作流结果 |
| `CPU/ViewStrideTranspose*`（含 MHA、Expand、Feedback、SGD/Adam） | CPU（GitHub Fork Actions） | `2ab2225` | **9 / 9 PASS** | PyTorch 黄金矩阵 20 组中 `neg_stride_flip_2d` 因无 `torch.flip` API 明确跳过，其余 **19 / 19 组**前向/反向/元数据对照通过 |
| `CUDA/ViewStrideTranspose*`（全套 CUDA 黄金对拍 + Expand + MHA + SGD/Adam） | BI-V150 (`ivcore11`) | `2ab2225` | **11 PASS / 1 Skipped** | `35 ms`；**9 / 9** 功能测试 + **2 / 2** 黄金套件全通过，`Bench` 跳过；`evidence/logs/2ab2225/gtest_cuda_vst_2ab2225.log` |
| `test_tensor_cuda` 全量 | BI-V150 (`ivcore11`) | `2ab2225` | **30 PASS / 2 Skipped** | `35 ms`；跳过单卡多设备 `CopiesAcrossAcceleratorDevices` 与 `Bench`；`evidence/logs/2ab2225/gtest_cuda_all_tensor_2ab2225.log` |
| `test_autograd_cuda` (`*Transform*:*Matmul*:*Slice*`) | BI-V150 (`ivcore11`) | `2ab2225` | **20 / 20 PASS** | `29 ms`，覆盖 Transform/Slice/Matmul 前反向回归；`evidence/logs/2ab2225/gtest_autograd_cuda_2ab2225.log` |
| Fork GitHub Actions：Format / IWYU / clang-tidy | Linux CPU | `7e2b94e` | **3 / 3 PASS** | `Check Code Format` (27s) / `IWYU` (3m28s) / `clang-tidy` (3m44s) 均通过（runs `48222655127/062/092`） |

### 3.3 BI-V150 **算子级微基准** A/B Profile（`INFINI_TRAIN_DISABLE_ZERO_COPY_MATMUL=1` vs `0`）

| 算子微基准场景 | `Contiguous-Copy` P50 | `Zero-Copy CUBLAS_OP_T` P50 | 算子级加速比 | 算子吞吐 (TFLOP/s) | 省去的临时拷贝显存 |
|---|---:|---:|---:|---:|---:|
| 2D `A(2048,2048)^T @ B(2048,2048)` | 1.0916 ms | **0.7709 ms** | **1.416×** | 15.74 → **22.29** | 16 MiB → **0 B** |
| 3D Batched `Q(16,512,64) @ K^T` | 0.2268 ms | **0.1302 ms** | **1.742×** | 2.37 → **4.12** | 2 MiB → **0 B** |
| 4D Attention `Q(4,16,512,64) @ K^T` | 0.5868 ms | **0.2726 ms** | **2.152×** | 3.66 → **7.88** | 8 MiB → **0 B** |
| 4D Attention Fwd+Bwd `(4,16,256,64)` | 0.7451 ms | **0.4581 ms** | **1.626×** | — | 前反向零拷贝 |
| 64 MiB `Transpose(0,1)` vs `Contiguous()` | 1.467 ms (91.5 GB/s) | **0.00285 ms (2.85 µs)** | **514×** | — | 64 MiB → **0 B** |

### 3.4 BI-V150 **端到端 Transformer 训练** A/B 实测（GPT-2 `d12` 124M，HEAD `2ab2225`）
> **严格实验条件说明**：同二进制 `build_cuda/gpt2 --model=d12 --device=cuda --batch_size=8 --sequence_length=128 --total_batch_size=1024 --num_iteration=10`，确定性合成 token 序列（`ntok=65536`），在 BI-V150 (`ivcore11`) 上同机连续对比 `INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK=1`（强制全路径连续化回退基线）与 `=0`（默认零拷贝优化）；原始日志均归档于 `evidence/logs/2ab2225/gpt2_e2e_*.log`。

| 精度与配置 | 平均单步耗时（全部 10 步 / 稳态 2–10 步） | 稳态吞吐 (tok/s) | 峰值显存 (`peak used` / `reserved`) | Loss 数值一致性 | `StridedFeedback` 数据搬运回退消减 |
|---|---|---:|---:|---:|---|
| **FP32 Baseline** (`FORCE_FALLBACK=1`) | `165.80 ms` / `167.81 ms` | `6,104` | `2,407 MB` / `3,502 MB` | 参考基线 (`11.027184 → 10.995030`) | `CudaTranspose`: 1,200 次；`CudaSlice`: 480 次；`Matmul`: 1,440 次（`TOTAL fallbacks=3,120`） |
| **FP32 Optimized** (`FORCE_FALLBACK=0`) | **`141.11 ms`** (-14.9%) / **`140.72 ms`** (**-16.1%, 1.193×**) | **`7,279`** (**+19.3%**) | **`2,299 MB`** (**-108 MB**) / `3,358 MB` (-144 MB) | **10/10 步完全一致** (`max |diff| = 0.000000`) | **`CudaTranspose` 0 次 (-100%)；`CudaSlice` 0 次 (-100%)**；`Matmul` 零拷贝 480 次（总计 `hits=2,160, fallbacks=1,080`） |
| **BF16 Baseline** (`FORCE_FALLBACK=1`) | `230.40 ms` / `237.84 ms` | `4,307` | `2,299 MB` / `3,600 MB` | 参考基线 (`11.027258 → 10.995051`) | `CudaTranspose`: 1,200 次；`CudaSlice`: 480 次；`Matmul`: 1,440 次（`TOTAL fallbacks=3,120`） |
| **BF16 Optimized** (`FORCE_FALLBACK=0`) | **`186.06 ms`** (-19.2%) / **`191.01 ms`** (**-19.7%, 1.245×**) | **`5,364`** (**+24.5%**) | **`2,245 MB`** (**-54 MB**) / `3,506 MB` (-94 MB) | `max |diff| = 0.000123`（正常 BF16 舍入区间） | **`CudaTranspose` 0 次 (-100%)；`CudaSlice` 0 次 (-100%)**；`Matmul` 零拷贝 720 次（总计 `hits=2,400, fallbacks=840`） |

---

## 四、后续收尾工作（Roadmap）
详见 [ACCEPTANCE_CHECKLIST_InfiniTrain.md](./ACCEPTANCE_CHECKLIST_InfiniTrain.md)。当前剩余最终阶段官方套件收口项：
1. 在具备 `/data1/shared/InfiniTrain-dev/` 权重与 `nsys` / `mcTracer` 的目标评测环境下，补跑官方 `scripts/run_models_and_profile.bash`（`test_config.json`，含 `Llama-3.2-1B BF16`）并留存硬件 profiler trace 截图。

---

## 五、合规附件与 AI 辅助披露
- 随本 PR 一并提交训练系统赛道专属的署名 [`HONOR_CODE.md`](./HONOR_CODE.md) 与 [`REFERENCE.md`](./REFERENCE.md)；
- 部分代码重构、黄金测试脚手架与文档整理在 AI 编码助手（Antigravity / Gemini）辅助下完成；所有架构设计边界确认、PyTorch 2.10.0 对拍、CPU/BI-V150 实机验证、算子级与模型级 Profile 复核及最终代码审查提交均由本人（李天明 / `determine123`）主导并承担全部责任。
