# InfiniTrain CIFAR-10 原生视觉训练系统技术报告（T2-2-2 · V6）

> **赛道**：2026 秋季启元人工智能大赛 · 训练系统赛道 `T2-2-2`  
> **目标平台**：CPU（Apple M5 Pro / x86-64 Linux）与 NVIDIA GeForce RTX 5090（Blackwell `sm_120`，CUDA 13.0，cuDNN 9.20.0）  
> **精度覆盖**：严格 FP32（全局关闭 TF32）+ 加分项 **V6 端到端 NHWC BF16 / FP16 混合精度（Blackwell Tensor Core）**  
> **覆盖模型**：ResNet-18（CIFAR 3×3 stem）与 MobileNetV2（`width_mult=1.0`，CIFAR 适配步幅：Stem `s=1` + Stage 2 `s=1`，`4×4` 终态特征图）

---

## 1. 系统总体架构、网络配置与设计规范

本项目基于 InfiniTrain 上游提交 `9df8a0c`，在原生 C++20/CUDA 框架内完成小型视觉模型训练全链路，不将任何核心计算 fallback 至 PyTorch 或第三方训练框架，且保持上游 `gpt2`、`llama3`、`mixtral`、`mnist`、`qwen3` 全部可执行文件与测试零破坏通过。

### 1.1 分层架构与框架参考

| 层次 | 关键源码路径 | 核心职责与设计参考 |
|---|---|---|
| **Tensor & Module / Autograd 层** | `infini_train/include/{tensor,autocast}.h`, `include/nn/modules/{module,vision}.h`, `src/nn/modules/{module,vision}.cc` | 参照 PyTorch `torch.nn` 接口设计 `Conv2d`、`BatchNorm2d`、`ReLU`、`ReLU6`、`MaxPool2d`、`AdaptiveAvgPool2d` 及融合入口 `FusedAddReLU`、`FusedBatchNorm2dReLU`；递归 `Train()`/`Eval()` 传播；严格区分 `parameters_` 与 `buffers_`；`Tensor::is_nhwc()` 轻量布局标记支撑端到端 NHWC 混合精度直通；`AutocastContext` 通过 `Detach()->To()` 仅转换前向张量避免冗余梯度转换 |
| **CPU 后端层** | `infini_train/src/kernels/cpu/{vision,vision_conv,cross_entropy,accumulate_grad,linear}.cc` | macOS 侧基于 Apple Accelerate CBLAS + SLEEF 3.9.0 NEON，Linux/通用侧基于 Eigen，严格对齐 PyTorch ATen 归约顺序与无偏方差语义 |
| **CUDA / PTX & V6 NHWC 后端层** | `infini_train/src/kernels/cuda/{vision,vision_cudnn,cast,elementwise,accumulate_grad,linear,cross_entropy}.cu` | **严格 FP32 路径**：cuDNN v9 Backend 确定性引擎调优（`HEUR_MODE_B`, `det=1`, `!tf32`）+ cuBLAS Pedantic 1×1/stride-2 GEMM + 内联 PTX 算子（`FusedAddReLU`、`FusedBnReLU`、`FusedMomentumSgdKernel`、3×3 Depthwise、Stem wgrad、Warp 归约 `PtxPoolAverage<4/16/64>`）；**V6 BF16/FP16 路径**：全链路原生 NHWC 激活零转置直通、Stem `C=3→8` 补齐对齐、1×1 零拷贝 `cuBLAS` Tensor Core GEMM（直出 FP32 `dW`）、3×3 滑窗合并访存 NHWC Depthwise、`LDG.128` 向量化 NHWC BN+ReLU 及纯 FP32 Warp 归约 |
| **优化器与调度层** | `infini_train/include/optimizer.h`, `src/optimizer.cc` | 实现 PyTorch 语义动量 `SGD`（`momentum=0.9`, `weight_decay=5e-4`, `nesterov=false`）及 `StepWithDeviceLR`（从 4B 设备端指针读取动态余弦 LR，兼容单次捕获 CUDA Graph） |
| **数据与异步流水线层** | `example/cifar10/{dataset.h,dataset.cc,model.cc,main.cc}` | 原生读取 CIFAR-10 二进制格式，预计算 `lut_[3][256]` + 无分支 `GetBatchInto` 直写双缓冲 pinned memory，与全图 CUDA Graph 重叠执行 |
| **单机双卡 DDP 与断点层** | `example/cifar10/{local_group.h,local_group.cc,main.cc}` | `fork` 双进程拓扑、非重叠尾批安全分片、256B 对齐连续扁平梯度缓冲区的单次 `ncclAllReduce`（PreMulSum 按实际样本数加权）及原子单文件全状态断点 |

### 1.2 非连续输入的统一处理方式

按照赛题“布局相关判断收敛在框架层，算子不各自实现一套”的设计边界：

- 框架层 `Tensor::IsContiguous()` 与 `Tensor::Contiguous()`（`infini_train/src/tensor.cc`）统一负责布局物化。`Transpose`、`Slice`（含跨步切片）在构造结果时将非连续视图物化为连续 NCHW 内存，确保下游 `Conv2d`、`BatchNorm2d`、`MaxPool2d` 无需重复实现跨步寻址逻辑；元素级向量化内核（`elementwise.cu`）显式通过 `IsContiguous()` 护栏决定是否启用 128-bit 向量化路径。
- 单元测试 `VisionCPU.GroupedConvolutionAfterTransposeAndStridedSlice`（`tests/module/test_vision.cc`）专项验证经过 `Transpose(2, 3)->Slice(2, 0, 4, 2)` 后的分组卷积前向输出、原始输入梯度与分组权重梯度均逐元素精确。

### 1.3 网络结构配置与各层输出 Shape（32×32 输入，验证来源：`example/cifar10/weights/manifest.json`）

两类网络配置在 C++（`example/cifar10/model.cc`）与 PyTorch 对标脚本（`example/cifar10/scripts/torch_reference.py`）中保持逐层 1:1 一致，紧凑二进制对齐样例存放于 `example/cifar10/weights/`（含完整 SHA-256 清单 `manifest.json`）。

#### ResNet-18（CIFAR 版，62 个可训练参数张量，总计 11,173,962 参数）

| 阶段 / 模块路径 | 算子配置 | 输出 Shape（`[N, C, H, W]`） |
|---|---|---|
| Stem (`features.0..2`) | `Conv2d(3→64, 3×3, s=1, p=1) + BN + ReLU` | `[N, 64, 32, 32]` |
| Stage 1 (`features.3..4`) | 2 × `BasicBlock(64→64, s=1)`（无下采样 shortcut） | `[N, 64, 32, 32]` |
| Stage 2 (`features.5..6`) | `BasicBlock(64→128, s=2, 1×1 skip)` + `BasicBlock(128→128, s=1)` | `[N, 128, 16, 16]` |
| Stage 3 (`features.7..8`) | `BasicBlock(128→256, s=2, 1×1 skip)` + `BasicBlock(256→256, s=1)` | `[N, 256, 8, 8]` |
| Stage 4 (`features.9..10`) | `BasicBlock(256→512, s=2, 1×1 skip)` + `BasicBlock(512→512, s=1)` | `[N, 512, 4, 4]` |
| Head (`pool` + `Flatten` + `fc`) | `AdaptiveAvgPool2d(1×1)` → `[N, 512]` → `Linear(512→10)` | `[N, 10]` |

#### MobileNetV2（`width_mult=1.0`, CIFAR 适配步幅，158 个可训练参数张量，总计 2,236,682 参数，前向 `87.98 M MACs/img`）

| 阶段 / 模块路径 | 算子配置（`t` 扩展比，`c` 通道，`n` 块数，`s` 首块步幅） | 输出 Shape（`[N, C, H, W]`） |
|---|---|---|
| Stem (`features.0..2`) | `Conv2d(3→32, 3×3, s=1, p=1) + BN + ReLU6` | `[N, 32, 32, 32]` |
| Stage 1 (`features.3`) | `InvertedResidual(t=1, c=16, n=1, s=1)`（3×3 DW + 1×1 线性投影） | `[N, 16, 32, 32]` |
| Stage 2 (`features.4..5`) | `InvertedResidual(t=6, c=24, n=2, s=1)`（1×1 Exp → 3×3 DW → 1×1 Proj） | `[N, 24, 32, 32]` |
| Stage 3 (`features.6..8`) | `InvertedResidual(t=6, c=32, n=3, s=2)`（`s=1` 块含残差 Add） | `[N, 32, 16, 16]` |
| Stage 4 (`features.9..12`) | `InvertedResidual(t=6, c=64, n=4, s=2)` | `[N, 64, 8, 8]` |
| Stage 5 (`features.13..15`) | `InvertedResidual(t=6, c=96, n=3, s=1)` | `[N, 96, 8, 8]` |
| Stage 6 (`features.16..18`) | `InvertedResidual(t=6, c=160, n=3, s=2)` | `[N, 160, 4, 4]` |
| Stage 7 (`features.19`) | `InvertedResidual(t=6, c=320, n=1, s=1)` | `[N, 320, 4, 4]` |
| Head (`features.20..22` + `pool` + `fc`) | `Conv2d(320→1280, 1×1) + BN + ReLU6` → `GAP(1×1)` → `Linear(1280→10)` | `[N, 10]` |

---

## 2. 算子数学推导与 V6 核心工程设计

### 2.1 视觉算子前向与反向推导

1. **`Conv2d`（含分组与 Depthwise）**：对第 $g$ 组输出通道 $c_o$：
   $$Y[n, c_o, h_o, w_o] = b[c_o] + \sum_{c_i \in \mathcal{C}_g}\sum_{k_h, k_w} X[n, c_i, h_o s_h - p_h + k_h, w_o s_w - p_w + k_w]\,W[c_o, c_i', k_h, k_w]$$
   反向分别求解转置卷积 $dX$、空间批归约 $dW = \sum_{n,h_o,w_o} dY \cdot X_{\text{patch}}$ 及 $db = \sum_{n,h_o,w_o} dY$。
   - **严格 FP32 路径**：CPU 侧使用 im2col + CBLAS/Eigen GEMM（无填充 1×1 零拷贝直算）；CUDA 侧按形状分派至 cuDNN v9 严格 FP32 自动调优引擎、cuBLAS Pedantic 1×1/stride-2 Im2Col GEMM 或内联 PTX `fma.rn.f32` 3×3 Depthwise / Stem 共享内存内核。
   - **V6 端到端 NHWC BF16 / FP16 路径**：在 `AutocastGuard` 下激活张量经 Stem `C=3→8` 补齐进入 **NHWC (`[N, H, W, C]`) 低精度直通域**并贯穿全网至 `AdaptiveAvgPool2d`：
     - **3×3 稠密卷积**：采用 cuDNN v9 Backend NHWC（联合 `HEUR_MODE_B` + `HEUR_MODE_A` 32 候选预热后自动调优，FP32 累加），实测单层 3×3 卷积在 RTX 5090 上稳定达到 **`174.8–188.7 TFLOPS`（83%–90% 硬件理论峰值）**；`Filter3x3NchwToNhwcKernel` 使用共享内存分块转置权重，零激活转置。
     - **1×1 Pointwise 卷积（含 `s=1/2`）**：在 NHWC 布局下 `[N*H*W, Ci]` 与 `[Co, Ci]` 天然行主序连续，前向 `Y = X W^T`、反向 `dX = dY W` 及反向 `dW = dY^T X`（直接输出 `CUDA_R_32F` 主梯度）全部直调零拷贝 `cublasGemmEx` Tensor Core GEMM，彻底消除 MobileNetV2 34 层 1×1 卷积的布局转换与 workspace 开销（102 次 GEMM 合计仅 `0.89 ms`）。
     - **3×3 Depthwise 卷积**：自研 `DepthwiseFwd3x3NhwcVec2Kernel`、`DepthwiseDx3x3NhwcVec2Kernel`（纵向三行寄存器滑窗 + `half2`/`bfloat162` 128B 合并访存，3× 降低全局读）与寄存器精简版 `DepthwiseDw3x3NhwcPartialLeanKernel`（横向三像素滑窗 + 共享内存归约直出 FP32 `dW`）。
2. **`BatchNorm2d` 与 `FusedBatchNorm2dReLU`**：令 $M = N \cdot H \cdot W$。训练态采用有偏方差 $\sigma_c^2 = \frac{1}{M}\sum(X-\mu_c)^2$ 归一化，以**无偏方差** $\frac{M}{M-1}\sigma_c^2$ 更新 `running_var` 并递增 `num_batches_tracked`；评估态冻结统计量。
   - 严格 FP32 路径下 Stage 0 大特征图采用融合 ReLU 门控的双阶段补偿归约；
   - **V6 NHWC BF16/FP16 路径**保持激活为低精度 NHWC 而全部参数、统计量与归约维持 **纯 FP32**（规避 RTX 5090 1/64 速率的 FP64 瓶颈）：统计阶段使用 `uint4` (`LDG.128`, 每线程 8 通道) 配合 Warp 洗牌与 2 KB 共享内存归约；终结阶段由 `BnFwd/BwdNhwcFinalizeWarpKernel` 以每通道 1 Warp 并行完成归约、预计算合并仿射系数（前向 1 次 FMA、反向 2 次 FMA）并融合计数更新；应用阶段以 `uint4` (`LDG.128`/`STG.128`) 单遍融合完成归一化 + ReLU/ReLU6（或反向 ReLU 门控 + `dX` 写回）。
3. **`FusedAddReLU`、`Add`、`ReLU`/`ReLU6`、`MaxPool2d`、`AdaptiveAvgPool2d`**：全部扩展 128-bit `uint4` 向量化 `BF16`/`FP16` 实现并透传 `is_nhwc`；`AddBackward` 对无广播残差连接新增单核双写 `CopyDualVec128Kernel`；`AdaptiveAvgPool2d` FP32 路径新增与 PyTorch 逐 bit 一致的 8×8 双半 Warp 归约核 `PtxPoolAverage64`，NHWC 路径下直接输出 `[N, C, 1, 1]` 无缝衔接 `Flatten → Linear`。
4. **`CrossEntropyLoss` 与动量 `SGD`**：交叉熵采用行最大值平移 `log-sum-exp`；动量 SGD 严格对齐 PyTorch `momentum=0.9, weight_decay=5e-4, dampening=0` 与按 epoch 余弦退火；`FusedMomentumSgdKernel` 单核更新全部 FP32 主权重与动量缓冲。

### 2.2 BatchNorm 状态、Checkpoint 原子恢复与单机双卡 DDP

- **Checkpoint 完整状态**：单文件原子保存（先写临时文件再 `rename`），包含模型全部参数、BN `running_mean`/`running_var`/`num_batches_tracked`、按名称索引的 SGD 动量缓冲、学习率调度器初始 LR 与进度、当前 `epoch`/`next`/`step` 与本轮累计指标；数据洗牌与增强完全由 `(seed, epoch, sample_idx)` 确定，恢复后精确复现。
- **单机双卡 DDP 适配方案**：`LocalGroup` 通过多进程 `fork` + NCCL communicator（CUDA）或 Unix socket pair（CPU）协同两张 GPU，每轮将 50,000 样本按交错无重叠策略切分；联合 `AllocateFlatGrads` 将模型全部梯度分配为 256B 对齐的单一连续显存块，并通过 `PrepareReduceOp` 在图捕获前缓存基于局部样本权重 $w_r = n_r / \sum_k n_k$ 的 `ncclRedOp_t`（PreMulSum），实现图内每步单次 `ncclAllReduce`。（本轮 V6 验收聚焦单卡 RTX 5090 开发机，双卡 V5 ResNet-18 DDP 历史实测见第 5 节说明。）

---

## 3. 与 PyTorch 的语义对齐与边界分析

### 3.1 语义对照表

| 特性维度 | InfiniTrain 实现 | PyTorch 参照 | 对齐状态 |
|---|---|---|---|
| `Conv2d`（普通 / 分组 / 1×1 / Depthwise） | NCHW（FP32）& NHWC（AMP），支持 `stride/padding/bias/groups`，`dilation=1` | `torch.nn.Conv2d` | 完全一致 |
| `BatchNorm2d` 训练/评估模式 | 训练用有偏方差归一化、无偏方差更新 `running_var`；递归 `Train()`/`Eval()` | `torch.nn.BatchNorm2d` | 完全一致 |
| `ReLU` / `ReLU6` / `MaxPool2d` / `AdaptiveAvgPool2d` | `MaxPool2d` 重叠窗口散加；`AdaptiveAvgPool2d` 支持 `output_size=1`（含 4/16/64 Warp 逐 bit 对齐） | `torch.nn` 对应模块 | 完全一致 |
| `CrossEntropyLoss` & `SGD` | log-sum-exp 稳定计算；`momentum=0.9, wd=5e-4, nesterov=False` | `nn.CrossEntropyLoss`, `optim.SGD` | 完全一致 |
| 算子融合透明性 | `Module::HasForwardHooks()` 感知探针自动退回未融合路径，保留 `StateDict()` 键名 | 独立子模块 | 语义与键值完全一致 |
| `Autocast` 混合精度（加分项） | `Conv2d`/`Linear` 降精度至 NHWC BF16/FP16 Tensor Core，`BN/ReLU/Add/GAP` 保留低精度激活并以 FP32 执行统计/主权重/梯度/SGD | `torch.amp.autocast('cuda')` + `channels_last` | 语义一致（FP16 采用图内静态 loss scale `S=128`） |

### 3.2 MVP 边界、未完全对齐项与后续可扩展方向

- **MVP 明确边界**：`Conv2d` 固定 `dilation = 1` 与零填充 `padding_mode = zeros`；`AdaptiveAvgPool2d` 面向视觉分类头支持 `output_size = (1, 1)`；非连续张量通过框架层 `Contiguous()` 物化；双卡 DDP 默认采用局部 BN 统计。
- **性能对标基准透明披露**：本报告所有 RTX 5090 PyTorch 吞吐基线均**关闭 `torch.backends.cudnn.deterministic = False`** 且采用 PyTorch 默认多张量 `torch.optim.SGD`（`foreach=True`），严格禁用 TF32 进行 FP32 公平对标；仅在严格 FP32 逐张量数值对齐（`verify_cpu.py` / `export_fixture.py`）中保留确定性 cuDNN 作为黄金数值参照。

---

## 4. 单元测试、严格 FP32 双端数值对齐与断点验收

### 4.1 单元测试与上游基线回归

- **视觉专项单元测试**（`tests/module/test_vision.cc`）：`VisionCPU.RecursiveModeAndUnbiasedRunningVariance`、`VisionCPU.PoolScatterAddsToRepeatedMaximum`、`VisionCPU.GroupedConvolutionAfterTransposeAndStridedSlice`、`VisionCPU.CrossEntropyRemainsFiniteForWidelySeparatedLogits` 全部通过。
- **全仓回归**：本地 CPU CTest **314/314 项全部通过（`1.13 s`）**；RTX 5090 CUDA CTest **10/10 组全部通过（`3.02 s`）**；上游基线二进制 `gpt2`、`llama3`、`mixtral`、`mnist`、`qwen3` 全部构建通过。

### 4.2 RTX 5090 严格 FP32 逐项误差分布（Stage 2 `s=1`，覆盖 `B ∈ {1, 8, 128} × H,W ∈ {32, 64}`）

全部比较均采用相同初始权重、相同输入、严格关闭 TF32。**RTX 5090 CUDA 全量 4,297 / 4,297 项 100% 通过（0 项超阈）**：

| 对比项（指标口径） | 设备 | 项数 | 均值 (`mean`) | 中位数 (`p50`) | `p95` | `p99` | 最大值 (`max`) | 阈值 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Forward logits** (`max_abs` / `rel_l2`) | CUDA | 24 | `1.02e-07` | `0.00e+00` | `4.77e-07` | `4.77e-07` | `4.77e-07` (`rel_l2 1.88e-07`) | `≤ 1e-3 / 1e-4` |
| **CrossEntropy Loss** (`max_abs`) | CUDA | 12 | `5.96e-08` | `0.00e+00` | `2.38e-07` | `2.38e-07` | `2.38e-07` | `≤ 1e-5` |
| **参数梯度** (`rel_l2`) | CUDA | 1,320 | `8.20e-07` | `0.00e+00` | `6.27e-06` | `8.32e-06` | `2.38e-05` | `≤ 1e-3` |
| **更新后参数 & BN Buffers** (`max_abs`) | CUDA | 2,616 | `4.14e-09` | `0.00e+00` | `2.98e-08` | `5.96e-08` | `1.30e-07` | `≤ 1e-5` |
| **3 步 Loss 轨迹** (`rel_l2`) | CUDA | 36 | `9.85e-05` | `0.00e+00` | `7.28e-04` | `1.44e-03` | `1.81e-03`（趋势全一致） | `≤ 1e-2` |
| **单算子 & 专用 PTX** (`max_abs`) | CUDA | 289 | `1.33e-04` | `0.00e+00` | `9.31e-05` | `8.35e-04` | `2.82e-02`（PTX 全部达标） | 全部通过 |

- **数据增强与断点续训**：训练/测试集 4 组数据对齐均达 `pixel_max_abs = 0`；`resnet18` 与 `mobilenetv2` 跨 epoch 断点续训均满足 `exact_state = exact_losses = exact_indices = true`。

---

## 5. 性能、显存、端到端收敛与加分项实测（RTX 5090 单卡 V6）

### 5.1 RTX 5090 单卡严格 FP32 吞吐与显存对标 PyTorch（`cudnn.deterministic=False`, `foreach=True`, `TF32=OFF`）

测试条件：单卡 RTX 5090（`sm_120`），Driver `580.105.08`，CUDA `13.0.88`，cuDNN `9.20.0`，PyTorch `2.12.1+cu130`，严格关闭 TF32，PyTorch 关闭 `cudnn.deterministic` 并启用默认 `foreach=True` 多张量 SGD，常驻真实 CIFAR-10 数据，预热 10 步、同步计时 30 步。

| 模型 | Batch | InfiniTrain V6 (img/s) | 单步耗时 | PyTorch (`det=False`) | **对标加速比** | InfiniTrain 峰值显存 | PyTorch 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 32 | **6,194.3** | 5.17 ms | 3,143.5 | **1.97×** | 391 MiB | 352 MiB |
| ResNet-18 | 64 | **9,366.9** | 6.83 ms | 3,956.4 | **2.37×** | 554 MiB | 503 MiB |
| ResNet-18 | 128 | **10,862.1** | 11.78 ms | 8,352.9 | **1.30×** | 800 MiB | 795 MiB |
| ResNet-18 | 256 | **10,145.0** | 25.23 ms | 10,235.6 | **0.99×** | **1,395 MiB** | 1,701 MiB |
| MobileNetV2 (`s=1`) | 32 | **8,098.5** | 3.95 ms | 1,119.0 | **7.24×** | **457 MiB** | 637 MiB |
| MobileNetV2 (`s=1`) | 64 | **10,963.2** | 5.84 ms | 2,142.9 | **5.12×** | **870 MiB** | 1,232 MiB |
| MobileNetV2 (`s=1`) | 128 | **11,880.1** | 10.77 ms | 5,445.2 | **2.18×** | **1,690 MiB** | 2,424 MiB |
| MobileNetV2 (`s=1`) | 256 | **11,673.9** | 21.93 ms | 9,180.0 | **1.27×** | **3,341 MiB** | 4,798 MiB |

> 双卡 DDP 参考（V5 2×RTX 5090 实测，ResNet-18 架构未变，本轮单卡优化暂未在双卡机重测）：ResNet-18 2-GPU FP32 DDP `B=256`（128/卡）达到 `19,026.5 img/s`（弱扩展 `1.70×`），20 轮 Top-1 `91.60%`；双卡不均分片加权梯度最大误差 `2.98e-08`（同输入 `0.0`），分片 `[25,000, 25,000]` 无重叠。

### 5.2 加分项：V6 端到端 NHWC BF16 / FP16 混合精度吞吐对标（16 组全覆盖，RTX 5090 单卡）

测试条件：常驻批预热 10 步、同步计时 50 步，对标同机 PyTorch `torch.amp.autocast('cuda')`（`cudnn.deterministic=False`, `foreach=True`）。

| 模型 | 精度模式 | Batch | InfiniTrain V6 (img/s) | 单步耗时 | PyTorch AMP (`det=False`) | **对标加速比** | InfiniTrain 峰值显存 |
|---|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 | **BF16** | 32 | **20,892.8** | 1.53 ms | 1,820.2 | **11.48×** | 257 MiB |
| ResNet-18 | **BF16** | 64 | **27,186.7** | 2.35 ms | 3,473.0 | **7.83×** | 369 MiB |
| **ResNet-18** | **BF16** | **128** | **35,398.9** | **3.62 ms** | 11,662.8 | **3.04×** | **547 MiB** |
| ResNet-18 | **BF16** | 256 | **39,128.3** | 6.54 ms | 13,305.1 | **2.94×** | 956 MiB |
| ResNet-18 | **FP16 (`S=128`)** | 32 | **20,362.4** | 1.57 ms | 1,645.1 | **12.38×** | 257 MiB |
| ResNet-18 | **FP16 (`S=128`)** | 64 | **26,997.3** | 2.37 ms | 3,320.1 | **8.13×** | 369 MiB |
| **ResNet-18** | **FP16 (`S=128`)** | **128** | **35,677.8** | **3.59 ms** | 9,639.6 | **3.70×** | **547 MiB** |
| ResNet-18 | **FP16 (`S=128`)** | 256 | **39,540.7** | 6.47 ms | 13,157.9 | **3.01×** | 956 MiB |
| MobileNetV2 (`s=1`) | **BF16** | 32 | **15,550.4** | 2.06 ms | 938.7 | **16.57×** | 242 MiB |
| MobileNetV2 (`s=1`) | **BF16** | 64 | **24,750.7** | 2.59 ms | 2,164.6 | **11.43×** | 453 MiB |
| **MobileNetV2 (`s=1`)** | **BF16** | **128** | **34,066.2** | **3.76 ms** | 3,760.2 | **9.06×** | **875 MiB** |
| MobileNetV2 (`s=1`) | **BF16** | 256 | **37,162.2** | 6.89 ms | 8,465.6 | **4.39×** | 1,720 MiB |
| MobileNetV2 (`s=1`) | **FP16 (`S=128`)** | 32 | **15,987.2** | 2.00 ms | 873.9 | **18.29×** | 242 MiB |
| MobileNetV2 (`s=1`) | **FP16 (`S=128`)** | 64 | **25,288.7** | 2.53 ms | 1,750.8 | **14.44×** | 453 MiB |
| **MobileNetV2 (`s=1`)** | **FP16 (`S=128`)** | **128** | **34,710.3** | **3.69 ms** | 3,436.3 | **10.10×** | **875 MiB** |
| MobileNetV2 (`s=1`) | **FP16 (`S=128`)** | 256 | **37,935.0** | 6.75 ms | 6,959.7 | **5.45×** | 1,720 MiB |

### 5.3 加分项：V0 → V5 → V6 CUDA Kernel 优化演进对比（`B=128`, RTX 5090 单卡）

| 优化对象与核心技术 | V5（NCHW 转换 + FP32 BN） | V6（全链路 NHWC + 向量化 BN + 零拷贝 1×1 + 滑窗 DW） | 实测提速 / 显存收益 |
|---|---|---|---|
| **ResNet-18 BF16 / FP16 单步** | `7.40 ms`（`17,302` / `17,286 img/s`） | **`3.62 / 3.59 ms`（`35,399` / `35,678 img/s`）** | **2.05× / 2.06×**；显存 `964 → 547 MiB`（**-43%**） |
| **MobileNetV2 (`s=1`) BF16 / FP16 单步** | `12.37 / 12.35 ms`（`10,347` / `10,367 img/s`） | **`3.76 / 3.69 ms`（`34,066` / `34,710 img/s`）** | **3.29× / 3.35×**；显存 `2,028 → 875 MiB`（**-57%**） |
| **消除激活 NCHW↔NHWC 与 Cast** | 占 ResNet-18 `27.6%`、MobileNetV2 `34.3%` | **激活布局转置 = 0 次**；`Autocast` 仅转换前向分离视图 | 消除 `2,400–4,300` 次/16步冗余拷贝核 |
| **NHWC 1×1 Pointwise GEMM** | cuDNN 布局转换 + 通用隐式 GEMM | 零拷贝 `cublasGemmEx`（`dW` 直出 FP32） | MobileNetV2 102 次 GEMM 总计仅 **`0.89 ms`** |
| **NHWC `LDG.128` BN + Pure-FP32 Warp** | FP32 NCHW cuDNN BN + 独立 ReLU Mask（`4.0 ms`） | `uint4` 128-bit 统计/应用 + 纯 FP32 Warp Finalize | MobileNetV2 52 层 BN 降至 **`1.35 ms`**，ResNet-18 20 层降至 **`0.45 ms`** |
| **NHWC 3×3 Depthwise 滑窗内核** | 回退 FP32 NCHW（`1.59 ms`） | `Vec2` 纵向三行滑窗 Fwd/dX + 横向三像素滑窗 dW | 17 层 Fwd `0.16 ms`、dX `0.20 ms`、dW `0.40 ms` |

### 5.4 加分项：V6 算子级 CUPTI Profiling 与 MFU 剖析（`B=128`, RTX 5090）

以 RTX 5090 峰值算力（FP32 `104.8 TFLOPS`、BF16/FP16 FP32-accum `209.5 TFLOPS`）计：

| 算子类别（稳态单步） | ResNet-18 FP32 | ResNet-18 BF16 (V6) | MobileNetV2 FP32 (`s=1`) | MobileNetV2 BF16 (V6) |
|---|---:|---:|---:|---:|
| **Conv2d (Fwd + dX + dW)** | 10.650 ms (85.8%) | **2.737 ms (77.9%, `155.7 TFLOPS` / `74.3% MFU`)** | 5.665 ms (54.2%) | **1.885 ms (55.6%)** |
| **BatchNorm2d / FusedBnReLU** | 1.088 ms (8.8%) | **0.451 ms (12.8%)** | 3.426 ms (32.8%) | **1.348 ms (39.8%)** |
| **Elementwise / AddReLU / Act** | 0.546 ms (4.4%) | **0.127 ms (3.6%)** | 1.082 ms (10.3%) | **0.052 ms (1.5%)** |
| **FusedMomentumSGD (1 Launch)** | 0.124 ms (1.0%) | **0.126 ms (3.6%)** | 0.022 ms (0.2%) | **0.023 ms (0.7%)** |
| **Cast / Pool / CE / Misc** | 0.012 ms (0.1%) | **0.074 ms (2.1%)** | 0.260 ms (2.5%) | **0.080 ms (2.4%)** |
| **单步 GPU 活跃总计 (全图内)** | **12.420 ms** (286 核) | **3.516 ms** (327 核，**GPU MFU `57.8%`**) | **10.455 ms** (518 核) | **3.388 ms** (640 核) |

### 5.5 完整 8 组单卡 20-Epoch CIFAR-10 端到端收敛与重载验收（`B=128`, 全图 CUDA Graph）

![RTX 5090 20-Epoch 训练曲线](results/rtx5090/training.png)

全部 8 组训练均完成 7,820 步（1,000,000 样本，含每轮尾批 80），8 份最终 checkpoint 重载评估均与 Epoch 20 逐位一致：

| 模型 | 精度模式 | 数据增强 | 20 轮耗时 | 20 轮均吞吐 (img/s) | 峰值显存 | **Epoch 20 Top-1** | 门槛 | 重载一致 |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| ResNet-18 | 严格 FP32 | 是 | 93.48 s (4.67 s/ep) | 10,697.4 | 885 MiB | **92.01%** | ≥ 80% | 精确一致 |
| ResNet-18 | 严格 FP32 | 否 | 94.71 s (4.74 s/ep) | 10,558.3 | 885 MiB | **86.35%** | ≥ 75% | 精确一致 |
| **ResNet-18** | **BF16 AMP (V6)** | 是 | **29.82 s (1.49 s/ep)** | **33,533.4** (**3.13×** FP32) | **633 MiB** | **91.92%** | ≥ 80% | 精确一致 |
| **ResNet-18** | **FP16 AMP (V6, `S=128`)** | 是 | **29.84 s (1.49 s/ep)** | **33,512.9** (**3.13×** FP32) | **633 MiB** | **91.78%** | ≥ 80% | 精确一致 |
| MobileNetV2 (`s=1`) | 严格 FP32 | 是 | 85.24 s (4.26 s/ep) | 11,731.6 | 1,708 MiB | **91.41%** | ≥ 70% | 精确一致 |
| MobileNetV2 (`s=1`) | 严格 FP32 | 否 | 85.23 s (4.26 s/ep) | 11,733.5 | 1,708 MiB | **88.76%** | ≥ 65% | 精确一致 |
| **MobileNetV2 (`s=1`)** | **BF16 AMP (V6)** | 是 | **30.01 s (1.50 s/ep)** | **33,318.6** (**2.84×** FP32) | **892 MiB** | **91.28%** | ≥ 70% | 精确一致 |
| **MobileNetV2 (`s=1`)** | **FP16 AMP (V6, `S=128`)** | 是 | **29.46 s (1.47 s/ep)** | **33,940.0** (**2.89×** FP32) | **892 MiB** | **91.17%** | ≥ 70% | 精确一致 |

---

## 6. 构建环境、代码质量门禁与复现命令

- **硬件与软件**：NVIDIA GeForce RTX 5090（`CMAKE_CUDA_ARCHITECTURES=120`），Driver `580.105.08`，CUDA `13.0.88`，cuDNN `9.20.0`，GCC `13.4.0`，CMake `3.31.8`，Ninja，PyTorch `2.12.1+cu130`。
- **测试与代码规范**：本地 CPU CTest **314/314**、RTX 5090 CUDA CTest **10/10**、严格 FP32 数值对齐 **4,297/4,297** 全部通过；全仓代码通过 `clang-format-16` 与 `Black` 格式门禁检查。

```bash
# 1. 构建训练程序与全部上游/单元测试（指定 sm_120）
CUDAARCHS=120 ./example/cifar10/gpu.sh build

# 2. CUDA CTest 回归（10/10 组）与全量严格 FP32 验收（4,297 项）
./example/cifar10/gpu.sh regression -j2 -E '^ContextParallelCUDA\.'
./example/cifar10/gpu.sh verify --full --single-gpu --output validation.json

# 3. 单卡 FP32 对标 PyTorch（关闭 cudnn.deterministic）
./example/cifar10/gpu.sh benchmark --batches 32 64 128 256 --pair-batch 0 --warmup 10 --steps 30 --output benchmark.json

# 4. 单卡 V6 BF16 / FP16 AMP 吞吐对标
build/sm120/cifar10 --device=cuda --mode=benchmark --model=resnet18 --batch=128 --warmup=10 --steps=50 --amp=bf16 --cuda_graph=true
python3 example/cifar10/scripts/torch_reference.py benchmark --device=cuda --model=resnet18 --batch=128 --warmup=10 --steps=50 --amp=bf16

# 5. 20 轮端到端训练（支持 --amp=fp32|bf16|fp16）
build/sm120/cifar10 --device=cuda --mode=train --model=resnet18 --batch=128 --epochs=20 --amp=bf16 --cuda_graph=true --checkpoint=resnet18_bf16.ckpt
build/sm120/cifar10 --device=cuda --mode=train --model=mobilenetv2 --batch=128 --epochs=20 --amp=fp16 --cuda_graph=true --checkpoint=mobilenetv2_fp16.ckpt
```
