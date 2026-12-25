# [2026秋季][T2-2-1] determine123 — InfiniTrain View / Stride / Transpose PR 技术与实测报告

> **目标仓库**：`InfiniTensor/InfiniTrain`（基线 `master @ 9df8a0c`）  
> **正式 Fork 分支**：`determine123/InfiniTrain` @ `2026-fall-determine123-T2-2-1`（正式 PR `#289` 源分支）  
> **赛题编号**：`T2-2-1`（以选手官网“我的赛题”报名记录为准）  
> **已验证代码 Commit**：**`2ea9ff10b8da15f9c964d830f128fb7f2f31457d`**（本次文档与实测日志归档提交相对 `2ea9ff10b8da` 保持 `infini_train/` 与 `tests/` 源码零改动）  
> **交付全貌**：在 `2ea9ff1` 上已完成 **Fork CI 4/4 全绿**、**NVIDIA RTX 5090 (`sm_120`) Stage 3A CUDA 正确性与 3 轮微基准**、**NVIDIA RTX 4090 (`sm_89`) Stage 3A 全套校验 + Stage 3B 端到端 3 轮交替 A/B（GPT-2 124M FP32/BF16 与 Llama-3.2-1B BF16）+ `PROFILE_MODE=ON` + `nsys` 硬件 Kernel 统计**，并在 **`277ea43`** 上完成了国产天数智芯 **BI-V150 (`ivcore11`)** 全量 CUDA 回归与算子微基准。所有跳过项、硬件显存限制与瓶颈诊断均如实披露。  
> **仓库隔离声明**：本 PR 与九齿开发赛道 `InfiniTensor/InfiniOps#1064` 完全隔离，互不改动。

---

## 一、设计文档（Design & Architecture）

### 1.1 Tensor 元数据、共享 Storage 生命周期与 In-place 安全边界（`tensor.h` / `tensor.cc`）
- **元数据与真实连续性**：新增 `strides_` 字段、`Strides()`、`StorageOffset()`（元素偏移）、`ByteOffset()`（字节偏移）及真实步长语义 `IsContiguous()`（按行主序从尾维检查 `dim == 1 || stride == expected`）。
- **Storage 生命周期与多视图别名（Aliasing）**：所有派生 View 共享底层 `std::shared_ptr<TensorBuffer> data_buffer_`，通过共享指针引用计数控制显存/内存生命周期；即使原母张量析构或重绑定，派生 View 仍安全持有 Storage 直到所有引用退出。`DataPtr()` 返回 `static_cast<char *>(data_buffer_->DataPtr()) + byte_offset_`，确保所有直接消费存储的核/拷贝看到正确起始偏移。
- **构造期越界与非法步长校验**：内部视图构造器 `Tensor(const Tensor &, size_t byte_offset, dims, strides)` 在构造时严格检查 `dims.size() == strides.size()`（否则抛 `std::invalid_argument`）、非负维度、`max_reach * element_size + byte_offset <= data_buffer_->Size()`（越界抛 `std::out_of_range`）。
- **In-place / 重写与类型转换保护**：`Tensor::CopyFrom`、`Tensor::To(Device)`、`AccumulateGrad::Backward` 与 `Tensor::To(same_dtype)` 对非连续输入/目标提供步长保持与显式连续化保护（同 dtype `Tensor::To` 保留原 `strides_` 与 `grad_` 步长）。
- **PyTorch 对齐 `ComputeViewStrides()` 与 `Reshape()`**：支持在非连续张量上零拷贝合并/拆分局部连续子维度（如 `(2,3,4,5).Transpose(0,1).View({3,2,20})`）；跨不连续维显式抛 `std::runtime_error`；`Reshape()` 先试零拷贝 `View()`，不兼容时安全回退 `Contiguous()->View()`。

### 1.2 零拷贝 `Transpose` / `Slice` / `Expand`、N-D `ContiguousForward` 与 Autograd 图隔离
- **零拷贝 `TransposeForward` / `TransposeBackward`**（CPU & CUDA）：O(1) 交换 `dims_` 与 `strides_` 并共享 `TensorBuffer`（支持 2D/3D/4D、负维度、自转置、链式转置，越界抛 `std::out_of_range`）。
- **零拷贝 `SliceForward`**（CPU & CUDA）：`new_strides[i] = in_strides[i] * steps[i]` 且 `elem_offset += starts[i] * in_strides[i]`；负步长抛 `std::invalid_argument`，越界抛 `std::out_of_range`。
- **零拷贝 `Expand` 与 `ExpandBackward`**（CPU & CUDA）：支持尾部对齐广播（`stride=0` 共享底层 Storage）与前导增维；反向沿被广播维与新增前导维做 Sum 归约，确保多消费者共享 Storage 梯度正确累加。
- **真实 N-D `ContiguousForward`**（CPU & CUDA）：通过 `infini_train::kernels::strided` 共享辅助计算任意维步长索引并展开拷贝（支持 `1/2/4/8B` 类型与 `stride=0` 广播读）。
- **Autograd 计算图与算子安全**：
  - 修复 CPU `Elementwise` `BinaryBackward` 非连续漏保，并在 `Cast`（CPU/CUDA strided kernel 与保护）、`Concat` / `Stack` / `SliceBackward` / `RepeatInterleave` / `AccumulateGrad` 补齐非连续安全逻辑；
  - CUDA `Elementwise` 为同形同 dtype 非连续 `UnaryForward` / `BinaryForward` / `EqualsScalar` 提供直读快路径（并修复 COREX 64-lane `WarpMask` 截断）；
  - 测试断言 `ExpectTensorsClose` 全程包入 `autograd::NoGradGuard`，防止断言内调用 `.Contiguous()` 污染计算图 `dependencies_number_`。

### 1.3 CUDA 零拷贝 `Matmul` 与线程安全 `StridedFeedback`
- 在 `kernels/cuda/matmul.cu` 通过 `PrepareBlasMatrix()` + `OuterBatchElemOffset` + `DispatchBatchedGemm` 识别 2D、3D、恒定 batch stride 4D 及非均匀外维 packed-QKV 4D 转置矩阵，在前向与双反向直接向 cuBLAS / ixBLAS 传 `CUBLAS_OP_T` / `CUBLAS_OP_N` + `lda/ldb` + `batch_stride`；非 BLAS 步长安全回退 `EnsureContiguous`。
- `utils::StridedFeedback` 全方法由 `mu_` 互斥锁保护（`Counters()` 按值返回快照），`force_fallback_` 与 `log_enabled_` 使用 `std::atomic<bool>`，通过 8 线程并发测试；统一接入 CUDA `Slice` / `Transpose` / `Matmul` / `Elementwise` / `Cast` / `RepeatInterleave` 与 CPU `Elementwise`，支持：
  - `INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK=1`：同二进制一键回退连续拷贝基线；
  - `INFINI_TRAIN_STRIDED_FEEDBACK_LOG=1|summary`：汇总零拷贝命中、回退计数与理由标签。

### 1.4 国产卡 COREX 5.0.0 轻量构建支持（`USE_COREX=OFF` 默认）
- 新增默认关闭的 `USE_COREX` 选项，不影响 NVIDIA `nvcc` 默认构建路径；支持国产天数智芯 BI-V150 (`ivcore11`) 原生编译与 CUDA 回归验证。

---

## 二、PyTorch 2.10.0 行为对齐与边界限制（Behavior Alignment & Scope）

| 能力类别 | 已对齐 PyTorch 2.10.0 行为 | 当前范围说明 / 后续改进空间 |
|---|---|---|
| 元数据与零拷贝视图 | `Strides()`、`StorageOffset()`、`IsContiguous()`、`View()`（含局部连续合并）、`Reshape()`、`Transpose()`、`Slice()`（正步长）、`Expand`（`stride=0` 广播及反向 Sum 归约）、同 dtype `To` 保留 stride、`SGD`/`Adam` 共享 Storage 多步更新 | 无明显语义缺口 |
| 异常与边界契约 | 非法非连续 `View` 抛 `std::runtime_error`；负步长 `Slice`/非法 `Expand` 抛 `std::invalid_argument`；越界 `Slice`/`Transpose`/strided 构造抛 `std::out_of_range` | `neg_stride_flip_2d` 因 InfiniTrain 未暴露 `torch.flip` 在黄金矩阵中明确跳过 |
| 非连续算子直通 | CUDA `Matmul`（2D/3D/4D 含外维 packed-QKV）、CUDA 非连续 `CastStridedKernel`、`RepeatInterleaveForwardStridedKernel`、同形非连续 `UnaryForward`/`BinaryForward`/`EqualsScalar`、`StridedFeedback` 开关与日志 | 跨形状广播的非连续 `Elementwise`（典型如 Llama-3.2-1B RoPE `[4,64,8,32]` + `[1,64,1,32]`）及 `RepeatInterleaveBackward` 仍经由 `StridedFeedback` 安全回退 `EnsureContiguous`（已在 `nsys` 中精确定位） |
| 端到端模型与硬件 Profile | RTX 4090 完成 GPT-2 124M（FP32/BF16）与 Llama-3.2-1B（对应 `test_config.json` `basic/1_bfloat16` 默认 `bs=4, seq=64, tot=256, num_iter=10`）**3 轮交替 A/B**、`PROFILE_MODE=ON` 与 `nsys` 硬件 trace | 24 GB RTX 4090 显存上限下 Llama-3.2-1B 全参数 BF16 已完整匹配 `basic/1_bfloat16` (`bs=4`, `peak used 23,047 MB`)；`bs=8/16/32/80`（含 `basic/2` 系列大 batch）在 `BackwardPartial` OOM |

---

## 三、跨平台测试验证与 A/B 实测报告

### 3.1 验证环境与复现命令
- **Fork CPU CI（Ubuntu / GCC 13.3.0）**：`-DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=ON -DBUILD_TEST=ON`，`ctest --test-dir build-cpu -L cpu --output-on-failure`
- **NVIDIA RTX 5090 (`sm_120`, 32 GB) / CUDA 12.8.61（`2ea9ff1` Stage 3A）**：
  ```bash
  cmake -S . -B build_5090 -GNinja -DUSE_CUDA=ON -DUSE_OMP=ON -DUSE_NCCL=OFF -DBUILD_TEST=ON \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
  ```
- **NVIDIA RTX 4090 (`sm_89`, 24 GB) / Driver 570.124.06 / CUDA 12.8.61 / Nsight Systems 2024.6.2（`2ea9ff1` Stage 3A + 3B）**：
  ```bash
  cmake -S . -B build_4090 -GNinja -DUSE_CUDA=ON -DUSE_OMP=ON -DUSE_NCCL=OFF -DBUILD_TEST=ON \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
  ```
- **Iluvatar BI-V150 (`ivcore11`, 32 GB) / COREX 5.0.0（`277ea43`）**：`-DUSE_CUDA=ON -DUSE_COREX=ON -DCOREX_ARCH=ivcore11 -DUSE_NCCL=OFF -DUSE_OMP=OFF -DBUILD_TEST=ON`

### 3.2 跨 4 平台单元测试与黄金对拍汇总

| 测试套件 | 运行平台 | 验证 Commit | 实测结果（Passed / Skipped / Failed） | 原始证据 |
|---|---|---|---|---|
| Fork GitHub Actions：Format / IWYU / clang-tidy | Linux | `2ea9ff1` | **3 / 3 PASS** (`Format`, `IWYU`, `clang-tidy`) | Runs `48326431723` / `48326431748` / `48326431791` |
| Fork `CPU Verify (train1)` (`ctest -L cpu` 全量) | Linux CPU | `2ea9ff1` | **328 项 0 失败**（含 `ViewStrideTransposeTest` **15 / 15 PASS**，19 Skipped 为 GPU/Bench 门控） | Run `48326509842` |
| `CUDA/ViewStrideTranspose*` (`FB=0`) | RTX 5090 (`sm_120`) | `2ea9ff1` | **17 PASS / 1 Skipped / 0 Failed**（`Bench` 默认跳过；`TOTAL hits=108 fallbacks=11`） | `evidence/logs/2ea9ff1/rtx5090_stage3a/stage3a_rtx5090_2ea9ff1.log` |
| `CPU/ViewStrideTranspose*` (`FB=0`) | RTX 5090 宿主机 | `2ea9ff1` | **17 PASS / 1 Skipped / 0 Failed** | 同上 |
| `test_tensor_cuda` / `test_autograd_cuda` (`FB=0/1`) / `test_dtype_cuda` | RTX 5090 (`sm_120`) | `2ea9ff1` | `tensor`: **36 PASS / 2 Skipped**；`autograd`: **143/143 PASS (`FB=0` & `FB=1`)**；`dtype`: **17/17 PASS** | 同上 |
| `CUDA/ViewStrideTranspose*` / `CPU` / `tensor` / `autograd` / `dtype` | RTX 4090 (`sm_89`) | `2ea9ff1` | `VST CUDA`: **17/17** (`1 Skipped`)；`VST CPU`: **17/17** (`1 Skipped`)；`tensor`: **36/36** (`2 Skipped`)；`autograd`: **143/143 (`FB=0/1`)**；`dtype`: **17/17** | `evidence/logs/2ea9ff1/rtx4090_stage3ab/gtest_*.log` |
| BI-V150 (`ivcore11`) 全量 CUDA 回归 | BI-V150 | `277ea43` | `VST`: **13/13** (`1 Skipped`)；`tensor`: **32/32** (`2 Skipped`)；`autograd`: **143/143 (`FB=0/1`)**；`dtype`: **17/17** | `evidence/logs/277ea43/*.log` |

### 3.3 跨平台**算子级微基准** 3 轮 A/B 汇总（`INFINI_TRAIN_RUN_BENCH=1`, `FB=1` vs `FB=0`）

> `TOTAL hits=0 fallbacks=631` (`FB=1`) vs `TOTAL hits=631 fallbacks=0` (`FB=0`) — 100% 消减受测路径回退。

| 算子微基准场景 | BI-V150 (`277ea43`) 均值与加速 | RTX 5090 (`2ea9ff1`, 3 轮均值) | RTX 4090 (`2ea9ff1`, 3 轮均值) |
|---|---|---|---|
| **2D `A(2048,2048)^T @ B(2048,2048)`** | `1.1049 → 0.7745 ms` (**1.427×**) | `0.4950 → 0.4932 ms` (**1.004×**, `~35 TFLOP/s`) | `1.0590 → 0.9761 ms` (**1.085×**, `16.2→17.6 TFLOP/s`) |
| **3D Batched `Q(16,512,64) @ K^T`** | `0.2395 → 0.1360 ms` (**1.760×**) | `0.0393 → 0.0328 ms` (**1.197×**, `13.4→17.2 TFLOP/s`) | `0.0371 → 0.0328 ms` (**1.134×**, `14.5→16.5 TFLOP/s`) |
| **4D Attention `Q(4,16,512,64) @ K^T`** | `0.5987 → 0.2793 ms` (**2.143×**) | `0.5316 → 0.5117 ms` (**1.039×**) | `1.4666 → 1.4689 ms` (**0.998×**, 持平) |
| **4D Attention Fwd+Bwd `(4,16,256,64)`** | `0.6231 → 0.4744 ms` (**1.313×**) | `0.0833 → 0.0695 ms` (**1.199×**) | `0.1032 → 0.0942 ms` (**1.096×**) |
| **64 MiB `Transpose(0,1)` vs 实拷贝 (P50)** | `1.4736 → 0.00357 ms` (**412.9×**) | `0.5795 → 0.00188 ms` (**308.3×**) | `1.7120 → 0.00275 ms` (**621.9×**) |

### 3.4 NVIDIA RTX 4090 (`sm_89`) **端到端模型 3 轮交替 A/B + `PROFILE_MODE=ON` + `nsys` 实测**（`2ea9ff1`）

#### (A) GPT-2 124M（`model=d12, bs=16, seq=256, tot=4096, 20 steps × 3 轮交替`，TinyShakespeare，原始日志 `evidence/logs/2ea9ff1/rtx4090_stage3ab/gpt2_*.log`）

| 精度与配置 | 稳态步耗时 (`steps 2–20`, `n=57`) | 稳态吞吐 (`tok/s`) | 峰值显存 (`used / reserved`) | Loss 一致性 | `StridedFeedback` 统计 (`20 steps`) |
|---|---:|---:|---:|---|---|
| **BF16 Baseline** (`FB=1`) | `95.051 ms` | `43,093.6` | `6,418 / 6,720 MB` | step1 `4.638884` → step20 `4.344412` | `TOTAL hits=0 fallbacks=6,240` |
| **BF16 Optimized** (`FB=0`) | `95.249 ms` (`0.998×`) | `43,004.7` | **`6,202 / 6,528 MB` (-216 / -192 MB)** | step1 `4.638884`；`max \|diff\| = 6.94e-3`（BF16 累积舍入） | **`TOTAL hits=6,960 fallbacks=0` (-100% 回退)** |
| **FP32 Baseline** (`FB=1`) | `129.526 ms` | `31,623.2` | `7,467 / 7,552 MB` | step1 `4.641943` → step20 `4.372358` | `TOTAL hits=0 fallbacks=6,240` |
| **FP32 Optimized** (`FB=0`) | `143.998 ms` (`0.900×`) | `28,444.9` | **`7,035 / 7,104 MB` (-432 / -448 MB)** | **20 步 Loss 有微小差异** (`max \|diff\| = 1.0e-6`) | **`TOTAL hits=6,480 fallbacks=0` (-100% 回退)** |

- **`PROFILE_MODE=ON`（GPT-2 BF16 `steps 1–4` 稳态均值/步，`gpt2.report.rank0`）**：
  - `SliceForward`: `1,838.8 µs → 163.3 µs` (**-91.1%**)；`TransposeForward`: `2,019.0 µs → 182.5 µs` (**-91.0%**)；`TransposeBackward`: `2,198.8 µs → 194.5 µs` (**-91.2%**)；三者合计 **`6,056.5 → 540.3 µs/step`（-91.1%）**。
- **`nsys` 硬件 Kernel 统计（GPT-2 BF16 `5 steps`，`nsys_gpt2_bf16_fb{1,0}_stats.txt`）**：
  - `ContiguousStridedCopyKernel`（`<uint>` + `<ushort>`）：由 **`840` 次（`18.626 ms`）降至 `240` 次（`6.967 ms`），调用次数 `-71.4%`、拷贝 GPU 耗时 `-62.6%`**；
  - `UnaryForwardStridedKernel`：`0 → 60` 次；`CastKernel` 中 `120` 次切入 `CastStridedKernel`；
  - RTX 4090 上 GPT-2 FP32 平均步耗增加 14.472 ms（+11.17%），峰值已用显存降低 432 MB。[FB=1](evidence/logs/2ea9ff1/rtx4090_stage3ab/nsys_gpt2_bf16_fb1_stats.txt) 和 [FB=0](evidence/logs/2ea9ff1/rtx4090_stage3ab/nsys_gpt2_bf16_fb0_stats.txt) 的 Nsight Systems 统计均来自 BF16。4D packed-QKV 的外层循环可能增加小矩阵 GEMM 的发射开销。需在相同 FP32 输入下交替采集两种模式的 CUDA API、GEMM 和拷贝耗时，才能判断该机制对步耗的影响。

#### (B) Llama-3.2-1B BF16（`unsloth/Llama-3.2-1B` FP32 LLMC 权重 5.6 GB，`16L, hidden=2048, head=32, kv_head=8, vocab=128256`，完整匹配 `scripts/test_config.json` `basic/1_bfloat16` 默认参数 `bs=4, seq=64, tot=256, num_iter=10` × 3 轮交替）

> **显存上限说明**：InfiniTrain 默认保留 FP32 参数 + FP32 梯度 + FP32 Adam 一二阶矩（静态占约 `22.4 GB`），在 24 GB RTX 4090 上实测 `bs=4`（即 `test_config.json` `basic/1_bfloat16`，`peak used 23,047 MB`）可无重计算稳态运行；而 `basic/2` 系列所需的 `bs=80`（以及 `bs=32/16/8`）均在 `BackwardPartial` OOM（`llama3_smoke_bs*.log`），待 32 GB+ 显卡补测。

| 配置 | 稳态步耗时 (`steps 2–10`, `n=27`) | 稳态吞吐 (`tok/s`) | 峰值显存 (`used / reserved`) | Loss 变化与一致性 | `StridedFeedback` (`10 steps`) |
|---|---:|---:|---:|---|---|
| **BF16 Baseline** (`FB=1`) | `83.406 ms` | `3,069.4` | `23,047 / 23,360 MB` | `4.898497 → 3.705098..3.71072` 单调收敛 | `TOTAL hits=0 fallbacks=4,971` |
| **BF16 Optimized** (`FB=0`) | `83.927 ms` (`0.994×`) | `3,050.5` | `23,047 / 23,456 MB` | step1 `4.898497 == 4.898497`，`→ 3.773..3.777`（BF16 `max \|diff\| 0.109`） | `Matmul(1920)/Cast(640)/Repeat(320)/Transpose(1600)/Slice(1451)` **0 回退**；`Elementwise` 回退 `5,120` 次，`RepeatBackward` `160` 次 |

- **`PROFILE_MODE=ON`（Llama-3.2-1B BF16 `steps 1–4` 稳态均值/步，`llama3.report.rank0`）**：
  - `SliceForward`: `1,391.5 µs → 373.0 µs` (**-73.2%**)；`TransposeForward`: `1,299.8 µs → 189.8 µs` (**-85.4%**)；`TransposeBackward`: `884.8 µs → 217.8 µs` (**-75.4%**)；三者合计 **`3,576.0 → 780.5 µs/step`（-78.2%）**。
- **`nsys` 硬件 Kernel 统计与瓶颈精确归因（`5 steps`，`nsys_llama3_bf16_fb{1,0}_stats.txt`）**：
  - `CastKernel<bf16,fp32>` 由 `1,700 → 1,380`（**-320**，转入 **`CastStridedKernel` 320 次**）；`RepeatInterleaveForwardStridedKernel` 激活 **`160`** 次、`UnaryForwardStridedKernel` 激活 `1` 次；
  - 实测发现 **`ContiguousStridedCopyKernel` 反而由 `1,521` 次升至 `2,800` 次**：`StridedFeedback` 精确定位了唯一原因——Llama-3.2-1B RoPE 对偶数/奇数维 `Slice([..., ::2])` 产出的非连续视图（`dims=[4,64,8,32], strides=[196608,3072,64,2]`）在下游与 `[1,64,1,32]` 的 `cos/sin` 做**跨形状广播二元运算**（`BinaryForward`/`BinaryBackward`）时触发 `elementwise_non_contiguous` 回退（10 步 `5,120` 次 = 5 步 `2,560` 次；外加 `RepeatInterleaveBackward` `80` 次）。`FB=1` 时由 `Slice` 预先拷贝 1 次消除后续 8 次回退；`FB=0` 下 `Slice` 零拷贝但广播 `Elementwise` 尚未支持非连续直读。如实暴露该 `nsys` 证据明确指出了下一阶段最关键的内核优化点（广播感知非连续 `BinaryStridedKernel`）。

---

## 四、后续优化方向（Roadmap）
1. **广播感知非连续 `Elementwise` CUDA 核（`BinaryForward` / `BinaryBackward`）**与 `RepeatInterleaveBackward` 步长直读：直接消除 Llama-3.2-1B RoPE 路径上由 `nsys` 定位到的 `5,120` 次拷贝回退，使 Llama-3.2-1B 端到端 `ContiguousStridedCopyKernel` 与步耗时同步大幅下降。
2. **4D 外维 packed-QKV 与小型 GEMM 启发式阈值**：在 `PrepareBlasMatrix` 针对极小矩阵单次启动成本与 `ContiguousForward` 带宽比增加代价门控（或融合 QKV 投影输出布局），避免高带宽 GPU 上多路小 GEMM 发射开销。

---

## 五、合规附件与 AI 辅助披露
- 随本 PR 一并提交训练系统赛道专属署名 [`HONOR_CODE.md`](./HONOR_CODE.md) 与 [`REFERENCE.md`](./REFERENCE.md)；
- 部分代码重构、黄金测试脚手架、自动化实验脚本与文档整理在 AI 编码助手（Antigravity / Gemini）辅助下完成；全部架构设计边界确认、PyTorch 2.10.0 对拍、CPU / BI-V150 / RTX 5090 / RTX 4090 实机复核、`nsys` 瓶颈归因及最终提交均由本人（李天明 / `determine123`）主导并承担全部责任。
