# [2026秋季][T2-2-1] determine123 — InfiniTrain View / Stride / Transpose PR 技术与实测报告

> **目标仓库**：`InfiniTensor/InfiniTrain`（基线 `master @ 9df8a0c`）  
> **正式 Fork 分支**：`determine123/InfiniTrain` @ `2026-fall-determine123-T2-2-1`（正式 PR `#289` 源分支）  
> **赛题编号**：`T2-2-1`（以选手官网“我的赛题”报名记录为准）  
> **已验证代码 Commit**：**`277ea432fafa3adcb5f2987148e629bee080f630`**（当前文档更新与日志归档相对 `277ea43` 保持 `infini_train/` 与 `tests/` 源码零改动）  
> **交付阶段定位**：已完成 Tensor 元数据、零拷贝 View/Transpose/Slice/Expand、`SGD`/`Adam` 共享 Storage 多步更新、CUDA 4D 外维 batch 零拷贝 `Matmul`、CUDA 非连续 `Elementwise`/`Cast` 保护、全链路并发安全 `StridedFeedback`、CoreX BI-V150 64-lane wavefront `WarpMask` 修复，并在 **`277ea43`** 上完成 **Fork CI 4/4 全绿**与 **BI-V150 定向 CUDA 全量复验**。待 **NVIDIA RTX 5090 至少 3 轮交替正式训练 A/B** 与基于 `/data1/shared` 权重的 `Llama-3.2-1B` + `run_models_and_profile.bash` + `nsys`/`mcTracer` 硬件 trace 收口后补入模型级最终数据（早期 `2ab2225` BI-V150 10 步 GPT-2 短程 smoke 仅单列作基线参考，不外推为收敛或新 HEAD 端到端数据）。  
> **仓库隔离声明**：本 PR 与九齿开发赛道 `InfiniTensor/InfiniOps#1064` 完全隔离，互不改动。

---

## 一、设计文档（Design & Architecture）

### 1.1 Tensor 元数据与共享 Storage 机制（`tensor.h` / `tensor.cc`）
- 新增 `strides_` 字段与公共访问接口：`Strides()`、`StorageOffset()`（元素偏移）、`ByteOffset()`（字节偏移）及真实步长语义的 `IsContiguous()`（按行主序从尾维检查 `dim == 1 || stride == expected`）。
- 新增共享 `TensorBuffer` 构造器 `Tensor(const Tensor &, size_t byte_offset, dims, strides)`，严格校验 `dims.size() == strides.size()`、非负维度、以及最大可达字节偏移不越出底层 `TensorBuffer::Size()`，越界或非法 rank 分别显式抛出 `std::out_of_range` / `std::invalid_argument`。
- 同 dtype 的 `Tensor::To(dtype)` 快路径显式保留原张量与 `grad_` 的 `strides_`（避免隐式破坏非连续视图步长）。
- 实现与 PyTorch `computeViewStrides` 对齐的 `ComputeViewStrides()`：
  - 支持在非连续张量上**零拷贝合并/拆分局部连续子维度**；
  - 对跨不连续维度的非法 `View` 显式抛出 `std::runtime_error`；
  - `Reshape()` 优先尝试零拷贝 `View()`，仅在不兼容时回退 `Contiguous()->View()`。

### 1.2 零拷贝 `Transpose` / `Slice` / `Expand`、N-D `ContiguousForward` 与算子保护
- **零拷贝 `TransposeForward` / `TransposeBackward`**（CPU & CUDA）：O(1) 交换 `dims_` 与 `strides_` 并共享底层 `TensorBuffer`（支持 2D/3D/4D、负维度、自转置、链式转置，越界维显式抛出 `std::out_of_range`）。
- **零拷贝 `SliceForward`**（CPU & CUDA）：按 `new_strides[i] = in_strides[i] * steps[i]` 与 `elem_offset += starts[i] * in_strides[i]` 生成共享底层 `TensorBuffer` 的非连续视图；负步长显式抛出 `std::invalid_argument`，越界显式抛出 `std::out_of_range`。
- **零拷贝 `Expand` 与 `ExpandBackward`**（CPU & CUDA）：支持尾部对齐广播（`stride=0` 共享底层存储）及前导增维；反向沿被广播及新增维执行精确 Sum 归约。
- **真实 N-D `ContiguousForward`**（CPU & CUDA）：实现任意维度非连续张量到行主序连续缓冲区的步长展开拷贝（支持 1/2/4/8B 数据类型及 `stride=0` 广播读）。
- **Autograd 与算子非连续安全守卫**：在 `AccumulateGrad::Backward`、`Tensor::CopyFrom`、`Tensor::To`、`Concat` / `Stack`、`SliceBackward`、CPU/CUDA `Cast`、CPU `Elementwise` 与 `tests/common/test_utils.h` 补齐非连续保护；CUDA `Elementwise` 为同 dtype `UnaryForward` / `BinaryForward` 与 `EqualsScalarForward` 提供非连续直读快路径并修复 CoreX/BI-V150 64-lane `WarpMask` 截断问题。

### 1.3 CUDA 算子级 `Matmul` 零拷贝优化与线程安全 `StridedFeedback`（`kernels/cuda/matmul.cu`, `utils/strided_feedback.*`）
- 在 `kernels/cuda/matmul.cu` 实现 `PrepareBlasMatrix()` 与 `OuterBatchElemOffset` + `DispatchBatchedGemm`：
  - 自动识别 2D、3D、恒定 batch stride 4D 以及非均匀外维 batch（例如 packed-QKV `[B, T, 3*H*D] -> Slice -> View -> Transpose(1, 2)` 形成的 `[B, H, T, D]`）转置布局，在前向与双反向 GEMM 中直接传递 `CUBLAS_OP_T` / `CUBLAS_OP_N` + `lda/ldb` + `batch_stride`；对非 BLAS 步长安全回退 `EnsureContiguous`。
- `utils::StridedFeedback` 统一接入 CUDA `Slice` / `Transpose` / `Matmul` / `Elementwise` 与 CPU `Elementwise`：
  - 支持 `INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK=1` 一键回退与 `INFINI_TRAIN_STRIDED_FEEDBACK_LOG=1|summary` 计数/快照汇总；
  - `RecordHit` / `RecordFallback` / `Counters`（按值快照） / `TotalHits` / `TotalFallbacks` / `DumpSummary` / `ResetForTest` 全部由 `mu_` 互斥锁保护，`force_fallback_` / `log_enabled_` 使用 `std::atomic<bool>`，无锁下标竞态已消除并通过 8 线程并发单测验证。

### 1.4 国产卡 COREX 5.0.0 轻量构建支持（`USE_COREX=ON`，默认 `OFF`）
- 新增 `USE_COREX` 选项（默认 `OFF`，**零影响 NVIDIA `nvcc` 默认构建路径**），在 COREX `clang++ -x ivcore --cuda-gpu-arch=ivcore11` 下使用 64 位 `WarpMask = unsigned long long` 与原生 fp16/bf16 桥接，通过国产 BI-V150 全套 CUDA 回归。

---

## 二、PyTorch 行为对齐分析与覆盖范围（Behavior Alignment & Scope）

| 能力类别 | 已对齐 PyTorch 2.10.0 行为 | 当前范围说明 / 后续计划 |
|---|---|---|
| 元数据与零拷贝视图 | `Strides()`、`StorageOffset()`、`IsContiguous()`、`View()`（含局部连续合并）、`Reshape()`、`Transpose()`、`Slice()`（正步长）、`Expand`（`stride=0` 广播与反向累加）、同 dtype `To` 保留 stride、`SGD`/`Adam` 共享 Storage 多步更新 | 无明显语义缺口 |
| 异常与边界契约 | 非法非连续 `View` 抛 `std::runtime_error`；负步长 `Slice` / 非法 `Expand` 抛 `std::invalid_argument`；越界 `Slice`/`Transpose`/strided 构造抛 `std::out_of_range` | `torch.flip` 未在 InfiniTrain 暴露故黄金矩阵跳过该项 |
| 非连续算子直通 | CUDA `Matmul`（2D/3D/4D 含外维 packed-QKV）、CUDA 非连续 `UnaryForward`/`BinaryForward`/`EqualsScalar`、`Cast` 非连续保护、`StridedFeedback` 全链路开关与日志 | 剩余非对称高维 `BinaryBackward` / 跨 dtype 非连续仍经由 `StridedFeedback` 安全回退并计数 |
| 端到端训练与硬件 Profile | CPU & BI-V150 CUDA 3 步 MHA 闭环、`SGD`/`Adam` 共享存储多步更新、4D QKV 反向梯度对拍与 8 线程并发统计全过（`277ea43`） | 待完成：NVIDIA RTX 5090 上同配置至少 3 轮交替正式 A/B、官方 `/data1/shared` 权重 `run_models_and_profile.bash` (`Llama-3.2-1B BF16`) 与 `nsys`/`mcTracer` trace |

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
- **国产 BI-V150（`ivcore11` / COREX 5.0.0 `clang++ 22.1.0`）CUDA 构建与全项测试**：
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
  cmake --build build_cuda --target test_tensor_cuda test_autograd_cuda test_dtype_cuda -j$(nproc)
  ```

### 3.2 单元测试与 PyTorch 2.10.0 黄金对拍汇总（最新双端实测 Commit `277ea43`）

| 测试套件 | 运行平台 | 验证 Commit | 通过 / 跳过 | 备注与原始日志 |
|---|---|---|---:|---|
| Fork GitHub Actions：Format / IWYU / clang-tidy | Linux | `277ea43` | **3 / 3 PASS** | `Check Code Format` (29s, `48309795091`) / `IWYU` (3m37s, `48309794673`) / `clang-tidy` (3m55s, `48309794454`) |
| `CPU/ViewStrideTransposeTest`（含 MHA、Expand、Feedback 并发、4D QKV 对拍、SGD/Adam） | CPU（GitHub Fork Actions） | `277ea43` | **11 / 11 PASS** (0 Skipped) | `CPU Verify (train1)` run `48309782927`；PyTorch 黄金矩阵可测 `19/19` 全过（`neg_stride_flip_2d` 跳过） |
| `ctest -L cpu` 全量 | CPU（GitHub Fork Actions） | `277ea43` | **324 项 0 失败** (305 PASS + 19 Skipped) | 19 项 Skipped 均为 CUDA/性能基准门控用例 |
| `CUDA/ViewStrideTranspose*` (`FORCE_FALLBACK=0`) | BI-V150 (`ivcore11`) | `277ea43` | **13 PASS / 1 Skipped** | `66 ms`；`11/11` 功能测试（含 4D QKV 与 8 线程并发）+ `2/2` 黄金套件全过，`Bench` 默认跳过；`evidence/logs/277ea43/gtest_cuda_vst_277ea43.log` |
| `test_tensor_cuda` 全量 | BI-V150 (`ivcore11`) | `277ea43` | **32 PASS / 2 Skipped / 0 Failed** | `63 ms`；跳过单卡多设备 `CopiesAcrossAcceleratorDevices` 与 `Bench`；`evidence/logs/277ea43/gtest_cuda_all_tensor_277ea43.log` |
| `test_autograd_cuda`（`*Transform*:*Matmul*:*Slice*` 与全量未过滤 `FB=0/1`） | BI-V150 (`ivcore11`) | `277ea43` | **核心 20/20 PASS；全量 143/143 PASS (`FB=0` & `FB=1`)** | 含 64-lane `WarpMask` 修复后的 `Float32MulBroadcastBackward{Across,Partial}LogicalWarps`；`evidence/logs/277ea43/gtest_autograd_cuda_all_fb{0,1}_277ea43.log` |
| `test_dtype_cuda` 全量（Scalar / Cast 分派） | BI-V150 (`ivcore11`) | `277ea43` | **17 / 17 PASS** | `184 ms`；`evidence/logs/277ea43/gtest_dtype_cuda_277ea43.log` |

*注：8 个修改后的源码/测试文件在 BI-V150 与本地 `git archive 277ea43` SHA-256 逐字节匹配清单见 `evidence/logs/277ea43/local_277ea43_sha256.txt` / `remote_277ea43_sha256.txt`；测试二进制 SHA-256 见 `binaries_sha256.txt`。*

### 3.3 BI-V150 **算子级微基准** A/B Profile（`277ea43`, `INFINI_TRAIN_RUN_BENCH=1`, `FORCE_FALLBACK=1` vs `0`）

| 算子微基准场景 | `FORCE_FALLBACK=1` 均值 | `FORCE_FALLBACK=0` 均值 | 算子级加速比 | 算子吞吐 (TFLOP/s) |
|---|---:|---:|---:|---:|
| 2D `A(2048,2048)^T @ B(2048,2048)` | `1.10493 ms` | **`0.774475 ms`** | **1.427×** | `15.55 → 22.11` |
| 3D Batched `Q(16,512,64) @ K^T` | `0.23945 ms` | **`0.136025 ms`** | **1.760×** | `2.24 → 3.95` |
| 4D Attention `Q(4,16,512,64) @ K^T` | `0.598734 ms` | **`0.27933 ms`** | **2.143×** | `3.58 → 7.74` |
| 4D Attention Fwd+Bwd `(4,16,256,64)` | `0.623103 ms` | **`0.474413 ms`** | **1.313×** | — |
| 64 MiB `Transpose(0,1)` vs 拷贝 (P50) | `1.47356 ms` | **`0.003569 ms`** | **412.9×** | — |

### 3.4 早期 BI-V150 **10 步 GPT-2 (`d12` 124M) 短程 smoke 参考**（仅对应 `2ab2225` 基线，不代表 `277ea43` 实测或收敛结论）
> **严格边界声明**：以下数据产出于较早提交 `2ab2225`（同二进制 `gpt2 --model=d12 --batch_size=8 --sequence_length=128 --total_batch_size=1024 --num_iteration=10`、合成 `ntok=65536` 数据，原始日志 `evidence/logs/2ab2225/gpt2_e2e_*.log`），仅作为短程端到端行为基线参考，不外推替代 `277ea43` 在 NVIDIA RTX 5090 上的多轮交替正式训练 A/B 或模型收敛证据。

| 精度与配置 (`2ab2225`) | 平均单步耗时（10 步 / 2–10 步） | 稳态吞吐 (tok/s) | 峰值显存 (`peak used` / `reserved`) | Loss 数值一致性 | `StridedFeedback` 回退消减 |
|---|---|---:|---:|---:|---|
| **FP32 Baseline** (`FB=1`) | `165.80 ms` / `167.81 ms` | `6,104` | `2,407 MB` / `3,502 MB` | 参考基线 (`11.027184 → 10.995030`) | `TOTAL fallbacks=3,120` |
| **FP32 Optimized** (`FB=0`) | `141.11 ms` / `140.72 ms` (**1.193×**) | `7,279` (**+19.3%**) | `2,299 MB` (**-108 MB**) / `3,358 MB` | 10/10 步逐比特一致 (`max |diff| = 0.000000`) | `CudaTranspose`/`CudaSlice` **-100%** |
| **BF16 Baseline** (`FB=1`) | `230.40 ms` / `237.84 ms` | `4,307` | `2,299 MB` / `3,600 MB` | 参考基线 (`11.027258 → 10.995051`) | `TOTAL fallbacks=3,120` |
| **BF16 Optimized** (`FB=0`) | `186.06 ms` / `191.01 ms` (**1.245×**) | `5,364` (**+24.5%**) | `2,245 MB` (**-54 MB**) / `3,506 MB` | `max |diff| = 0.000123` | `CudaTranspose`/`CudaSlice` **-100%** |

---

## 四、后续收尾工作（Roadmap）
详见 [ACCEPTANCE_CHECKLIST_InfiniTrain.md](./ACCEPTANCE_CHECKLIST_InfiniTrain.md)。当前剩余收口项（等待 RTX 5090 补货或共享评测机接入后立即执行）：
1. **NVIDIA RTX 5090 至少 3 轮交替正式 A/B**：在固定模型、真实数据集、seed、batch 与步数下跑通 `277ea43` 的 CUDA 全量测试与交替 A/B；
2. **官方套件与硬件 Profiler**：在具备 `/data1/shared/InfiniTrain-dev/` 权重的评测环境下补跑 `scripts/run_models_and_profile.bash`（`test_config.json`，含 `Llama-3.2-1B BF16`）与 `nsys`/`mcTracer` 搬运 kernel 统计截图。

---

## 五、合规附件与 AI 辅助披露
- 随本 PR 一并提交训练系统赛道专属的署名 [`HONOR_CODE.md`](./HONOR_CODE.md) 与 [`REFERENCE.md`](./REFERENCE.md)；
- 部分代码重构、黄金测试脚手架与文档整理在 AI 编码助手（Antigravity / Gemini）辅助下完成；所有架构设计边界确认、PyTorch 2.10.0 对拍、CPU/BI-V150 实机验证、算子级与模型级 Profile 复核及最终代码审查提交均由本人（李天明 / `determine123`）主导并承担全部责任。
