# InfiniTrain 小型视觉模型训练支持技术报告

- 分支与 PR：`feature/cifar10-vision`（https://github.com/InfiniTensor/InfiniTrain/pull/301）
- 模型：ResNet-18（CIFAR 变体）、MobileNetV2（`width_mult = 1.0`）
- 软硬件环境：1× / 2× NVIDIA GeForce RTX 5090（`sm_120`, 32 GB, Driver 610.43.02）、Intel Xeon Platinum 8358P @ 2.60 GHz、Ubuntu Linux 5.15、CUDA 12.8、cuDNN 9.7.0、NCCL 2.26.5、PyTorch `2.6.0a0+ecf3bae40a.nv25.01`、CMake 3.24+、GCC 11+

## 摘要

本次改动在 InfiniTrain 原有的 Tensor、Autograd、Module、Optimizer、Checkpoint 和 CPU / CUDA Backend 之上，增加了小型卷积网络训练所需的视觉算子（`Conv2d`、`BatchNorm2d`、`ReLU`、`ReLU6`、`MaxPool2d`、`AdaptiveAvgPool2d`、`Flatten`）、`Module::train()`/`eval()` 与 buffer 机制、带 momentum/weight decay 的 `SGD`、多维 `DataLoader` 与无重叠 DDP 分片、BF16/FP16 混合精度（`Autocast` + `GradScaler`）以及 `example/cifar10/` 训练和验证管线。所有视觉算子均用 C++17 / CUDA 实现，不依赖 cuDNN 或外部深度学习框架。

测试与实验结果概括如下：新增 19 项视觉单元测试（CUDA 19/19 通过，CPU 16 通过、3 项 CUDA 专项自动跳过），全仓库 CPU-only `ctest` 330/330、CUDA `ctest` 26/26 全部通过，`clang-format-16`、`Black`、`clang-tidy-18` 与 `IWYU` 检查均无报错。在 CIFAR-10 基准配置（20 epoch、`global_bs = 128`、随机裁剪与水平翻转）下，ResNet-18 单卡测试精度为 FP32 92.29% / BF16 92.61% / FP16 92.40%，双卡 DDP 为 92.41%（FP32）/ 92.18%（BF16）/ 92.27%（FP16）；MobileNetV2 单卡为 FP32 76.60% / BF16 79.50% / FP16 78.70%，双卡 DDP 为 76.35%（FP32）/ 71.05%（BF16）。性能方面，单卡 ResNet-18 FP32 吞吐为 6,196 samples/s（PyTorch FP32 的 46.0%，不同 batch size 下为 44.7%–61.1%），BF16 为 13,985 samples/s（PyTorch FP32 的 103.8%，显存减少 43.5%）；双卡 ResNet-18 弱扩展加速比最高 1.985×，MobileNetV2 单双卡吞吐均高于同配置 PyTorch。

未覆盖范围主要有两点：一是按赛题 4.5 节要求，CPU 端只做数值对齐、12 线程吞吐基准和断点续训验证，没有跑完完整的 20 epoch；二是 `clang-tidy` 和 `IWYU` 沿用仓库 CI 的 CPU-only 编译数据库配置，不覆盖 `.cu` 文件，`.cu` 代码通过了 `clang-format-16`、`nvcc`（`sm_120`）编译及全部 CUDA 单测和端到端训练验证。

---

# 一、设计文档

## 1.1 分层设计与基础库依赖

视觉部分没有改动框架的核心抽象，直接沿用 InfiniTrain 既有的四层调用链：最上层是 `example/cifar10/` 里的模型定义、数据集和训练入口；往下是 `infini_train/include/nn/modules/vision.h` 与 `src/nn/modules/vision.cc` 提供的 `Module` 公共接口；再往下是 `infini_train/include/autograd/vision.h` 与 `src/autograd/vision.cc` 中的 `autograd::Function` 实现，负责入口连续性/dtype 校验、按需保存反向张量以及通过 `Dispatcher` 分发；最底层是 `infini_train/src/kernels/cpu/vision.cc` 和 `infini_train/src/kernels/cuda/vision.cu` 中的算子 kernel。

基础库使用情况说明如下：运行时不会 fallback 到 PyTorch 或其他深度学习框架，也没有引入 cuDNN。CUDA 端只复用了仓库已有的 `Dispatcher` 下的 `Gemm` 接口（底层 cuBLAS）和 CUDA Toolkit 自带的 `cub::BlockReduce`；CPU 端复用了仓库已引入的 `Eigen/Dense`（通过 `Eigen::Map` 做零拷贝矩阵乘）和 OpenMP。

## 1.2 视觉算子实现与反向推导

特征图统一用 `NCHW` 布局，卷积核权重用 `OIHW`（`[C_out, C_in / groups, K_H, K_W]`）布局。当前 `dilation` 固定为 `(1, 1)`，输出高宽按标准公式计算：

$$H_{\text{out}} = \left\lfloor \frac{H + 2 P_H - K_H}{S_H} \right\rfloor + 1, \quad W_{\text{out}} = \left\lfloor \frac{W + 2 P_W - K_W}{S_W} \right\rfloor + 1$$

### 1.2.1 `Conv2d`

设输入 $X \in \mathbb{R}^{N \times C \times H \times W}$、权重 $W \in \mathbb{R}^{C_{\text{out}} \times (C/G) \times K_H \times K_W}$、偏置 $b \in \mathbb{R}^{C_{\text{out}}}$、输出 $Y \in \mathbb{R}^{N \times C_{\text{out}} \times H_{\text{out}} \times W_{\text{out}}}$，令 $K = (C/G) K_H K_W$、$P = H_{\text{out}} W_{\text{out}}$。每个分组 $g \in [0, G)$ 独立展开为 $\text{col}_{n,g} \in \mathbb{R}^{K \times P}$，前向与反向关系如下：

$$Y_{n,g} = W_g \cdot \text{col}_{n,g} + b_g \mathbf{1}^T$$

$$\text{dcol}_{n,g} = W_g^T \cdot dY_{n,g}, \quad dX_{n,g} = \text{col2im}(\text{dcol}_{n,g}), \quad dW_g = \sum_{n=0}^{N-1} dY_{n,g} \cdot \text{col}_{n,g}^T, \quad db_c = \sum_{n=0}^{N-1} \sum_{p=0}^{P-1} dY_{n,c,p}$$

在 `infini_train/src/autograd/vision.cc:164-219` 中，`Conv2d::SetupContext` 会检查 `ctx_.needs_input_grad()`，仅在需要 `grad_weight` 时保存 `input`，仅在需要 `grad_input` 时保存 `weight`，这样像第一层 `conv1` 输入图像不需要梯度时就直接跳过 `Conv2dBackwardInput`。

CUDA 端（`infini_train/src/kernels/cuda/vision.cu`）按卷积形态分三条路径：

1. `3x3` Depthwise 特化路径（`groups > 1`、`c_per_group == 1`、`oc_per_group == 1`、`kh == kw == 3`，模板支持 FP32 / BF16 / FP16）。前向每线程直接算一个输出像素并融合 bias，内部用 FP32 累加、3×3 循环展开，不分配 `im2col` 缓冲；输入反向按输入像素做 gather 归约，不用 `atomicAdd`，结果确定；权重反向给每个卷积核系数分一个 128 线程 block，线程内 FP32 累加后通过 `cub::BlockReduce<double, 128>` 归约，混合精度下直接输出 FP32 梯度。
2. `groups == 1` 的全 Batch Packed GEMM 路径（覆盖 ResNet-18 全部卷积和 MobileNetV2 的 `1x1` / Stem / Head 卷积，支持 FP32 / BF16 / FP16 Tensor Core）。把 $N$ 个样本沿列拼成 $M = N \cdot H_{\text{out}} \cdot W_{\text{out}}$，前向、输入反向、权重反向各自只调 1 次大矩阵 cuBLAS GEMM。针对高频形状做了三处优化：`3x3 s=1 p=1` 前向用共享内存分块（`Im2ColPacked3x3S1P1SharedKernel`）载入带 1 像素 halo 的 tile 减少重复访存，输入反向用展开后的 gather kernel（`Col2ImGather3x3S1P1Kernel`）避免 `atomicAdd`；`1x1 s=1 p=0` 和输出写回在 `plane >= 16` 且对齐时用 `float4`/`uint4` 2D 向量化拷贝，在 `plane < 16`（如 MobileNetV2 末层 `1x1`/`2x2`、`C=1280`）时走 1D `int32` 路径，避开原先 `dim3(C, N)` 发射大量单元素 block 的开销，`N == 1` 且 `1x1` 时直接复用输入指针；偏置梯度（`BiasGradKernel`）每通道 256 线程配合 `cub::BlockReduce<double, 256>` 直接产出 FP32 梯度。
3. 一般分组卷积路径（`groups > 1` 且非 `3x3` depthwise）。展开为 `[N * G, K, P]`，前向和输入反向走 strided batched GEMM，输入反向经确定性 `Col2ImGatherGroupedKernel` 写回，权重反向按 `(grp, n)` 累加。

CPU 端（`infini_train/src/kernels/cpu/vision.cc`）对 `groups == 1` 的前向与输入反向按样本 `n` 做 OpenMP 并行，每线程复用私有的 `col` 缓冲区调 `Eigen::Map` GEMM，`1x1 s=1 p=0` 直接在原始特征平面上矩阵乘跳过展开；权重反向沿 batch 按 `kBatchTile = 8` 分块，块内并行展开后再按输出通道切片并行乘加，既限制临时内存占用，又保证累加顺序固定。`groups > 1` 的前向和输入反向按 `(n, grp)` `collapse(2)` 并行，权重反向按 `grp` 并行，偏置梯度按通道并行并用 `double` 累加。

### 1.2.2 `BatchNorm2d`

设输入 $X \in \mathbb{R}^{N \times C \times H \times W}$，每通道元素数 $m = NHW$。训练模式（`training_ || !track_running_stats_`）下用当前 batch 的有偏方差做归一化，并用无偏方差 $\frac{m}{m-1}\sigma_c^2$ 更新运行统计量：

$$\mu_c = \frac{1}{m}\sum_{n,p} x_{n,c,p}, \quad \sigma_c^2 = \frac{1}{m}\sum_{n,p}(x_{n,c,p} - \mu_c)^2, \quad \text{invstd}_c = \frac{1}{\sqrt{\sigma_c^2 + \varepsilon}}$$

$$y_{n,c,p} = \gamma_c (x_{n,c,p} - \mu_c)\text{invstd}_c + \beta_c$$

$$\text{running\_mean}_c \leftarrow (1-\alpha)\text{running\_mean}_c + \alpha \mu_c, \quad \text{running\_var}_c \leftarrow (1-\alpha)\text{running\_var}_c + \alpha \frac{m}{m-1}\sigma_c^2$$

评估模式直接使用 `running_mean` 和 `running_var` 计算 $\text{invstd}_c$，不修改 buffer。反向传播中，记 $S_{dy,c} = \sum_{n,p} dy_{n,c,p}$、$S_{dy\cdot x\mu,c} = \sum_{n,p} dy_{n,c,p}(x_{n,c,p}-\mu_c)$，参数梯度在两种模式下均为 $d\beta_c = S_{dy,c}$、$d\gamma_c = S_{dy\cdot x\mu,c}\cdot \text{invstd}_c$；输入梯度在训练态为

$$dx_{n,c,p} = \frac{\gamma_c \cdot \text{invstd}_c}{m}\Big(m \cdot dy_{n,c,p} - S_{dy,c} - (x_{n,c,p}-\mu_c)\cdot \text{invstd}_c^2 \cdot S_{dy\cdot x\mu,c}\Big)$$

评估态则退化为 $dx_{n,c,p} = dy_{n,c,p}\cdot \gamma_c \cdot \text{invstd}_c$。

CUDA 端实现时遇到了两个硬件相关问题：一是 RTX 5090 这类消费卡的 FP64 吞吐只有 FP32 的 1/64，最初在逐元素循环里直接用 `double` 累加拖慢了 BN；改为线程内循环用纯 FP32 + Welford / Chan 并行方差合并，只在 256 线程 `cub::BlockReduce` 和跨 block 合并阶段用 `double` 后，速度上来且精度不受影响（单测在 $m=32768$ 下相对误差 $< 1.1\times 10^{-7}$）。二是不同模型的 BN 特征图尺寸差别很大：给所有层无条件开多 block 拆分统计时，ResNet-18 变快了，但 MobileNetV2 的 52 个小 BN 层因每层发 3 个 kernel 反而变慢（详见 3.6 节）。因此最终改为按尺寸自适应分派：满足 `N >= 8 && C < 256 && N * plane >= 32768` 时走多 block 并行统计 + `float4` 写回，其余走单 block 单 kernel 融合遍历。同时 BN 前反向直接接受和输出 BF16 / FP16 激活，内部参数与统计量仍维持 FP32，避免层间频繁插入 `Cast`。

### 1.2.3 其余视觉算子与框架扩展

| 组件 | 语义与反向 | 实现要点 |
|---|---|---|
| `ReLU` / `ReLU6` | $y=\max(x,0)$，$dx=\mathbb{I}(x>0)dy$；$y=\min(\max(x,0),6)$，$dx=\mathbb{I}(0<x<6)dy$ | 端点 0、6 梯度为 0；CPU 走 OpenMP，CUDA FP32 走 `float4` 向量化、16-bit 走 grid-stride |
| `MaxPool2d` | 窗口取最大并记录 flat argmax `indices_`；反向 $dx[\text{idx}_k]\mathrel{+}=dy_k$ | `indices_` 存为 `int64` 内部成员不暴露给图输出；CUDA 反向用 `fastAtomicAdd` 处理重叠窗口 |
| `AdaptiveAvgPool2d` | 动态区间 $i_0=\lfloor o_i H/O_H\rfloor$、$i_1=\lceil(o_i+1)H/O_H\rceil$ 内均值；反向累加 $dy / \lvert W_{o_i,o_j} \rvert$ | 支持任意 `output_size`；CUDA 反向采用确定性 gather（`1x1` 直接除以 `H*W`），无 `atomicAdd` |
| `Flatten` | 合并 `[start_dim, end_dim]`（默认 `1..-1`） | 委托 `Tensor::Flatten` 自动反传 |
| `Add` / `Linear` / `CrossEntropyLoss` | 复用仓库已有算子 | 为 `elementwise.cu` 和 `linear.cu` 补了 `kFLOAT16` 分发以支持 FP16 训练 |
| `SGD` | 按 `torch.optim.SGD` 顺序执行 weight decay、momentum（首步 `buf=g`）/ dampening / nesterov、参数更新 | CPU / CUDA 新增 `SgdAccumulateGrad`；`momentum != 0` 时持久化 `sgd.momentum_buffer.<name>` 与 `sgd.step` |
| `DataLoader` | 修复 `Stack()` 保留 `{N, d0, d1, ...}` 多维形状；增加 `mt19937_64` per-epoch `shuffle` 与 `set_seed()` | `DistributedDataLoader` 增加 `drop_last=false` 与 `BatchIndices()`，默认 `drop_last=true` 保持兼容 |

## 1.3 网络结构、各层 Shape 与初始化

两个网络定义在 `example/cifar10/net.h` 和 `net.cc` 中，层数、通道数和 `zero_init_residual` 等配置统一抽到了 `example/cifar10/model_config.json`，C++ 代码和 Python 对标脚本共用同一份配置。所有 `state_dict` 键名与 `torchvision` 完全一致，权重可直接互载。

ResNet-18（CIFAR 变体）将 Stem 改为 `Conv3x3(3→64, s=1, p=1, bias=false)` + `BN(64)` + `ReLU`（去掉 ImageNet 的 `7x7/s2` 与 `MaxPool2d` 以保留 `32x32` 空间尺寸），分类头输出 10 类。共有 11,173,962 个可训练参数（62 个张量）、9,620 个 BN buffer 元素（60 个张量），合计 122 个 `state_dict` 键：

| 模块前缀 | 层配置 | 输出 Shape（`N×3×32×32`） | Shortcut |
|---|---|---|---|
| `conv1`, `bn1`, `relu` | `Conv3x3(3→64, s=1, p=1)` → `BN(64)` → `ReLU` | `[N, 64, 32, 32]` | - |
| `layer1.0..1` | 2 × `BasicBlock(64→64, s=1)` | `[N, 64, 32, 32]` | Identity |
| `layer2.0..1` | `BasicBlock(64→128, s=2)` + `BasicBlock(128→128, s=1)` | `[N, 128, 16, 16]` | `Conv1x1(64→128, s=2)` + `BN(128)` |
| `layer3.0..1` | `BasicBlock(128→256, s=2)` + `BasicBlock(256→256, s=1)` | `[N, 256, 8, 8]` | `Conv1x1(128→256, s=2)` + `BN(256)` |
| `layer4.0..1` | `BasicBlock(256→512, s=2)` + `BasicBlock(512→512, s=1)` | `[N, 512, 4, 4]` | `Conv1x1(256→512, s=2)` + `BN(512)` |
| `avgpool`, `flatten`, `fc` | `AdaptiveAvgPool2d(1)` → `Flatten(1)` → `Linear(512→10)` | `[N, 10]` | - |

MobileNetV2（`width_mult = 1.0`）按 `torchvision.models.mobilenet_v2` 的 `inverted_residual_setting` 实现。每个 `InvertedResidual(in_c, out_c, s, t)` 包含可选的 `1x1` Expand（$t \ne 1$）、`3x3` Depthwise（`groups = hidden`）和 `1x1` Project，当 $s=1$ 且输入输出通道相等时加残差连接；分类头使用 `Sequential(Identity, Linear(1280, 10))` 保持 `classifier.1.*` 键名一致。共有 2,236,682 个可训练参数（158 个张量）、34,164 个 BN buffer 元素（156 个张量，52 个 BN 层），合计 314 个 `state_dict` 键：

| `features` 索引 | `(t, c, n, s)` | 通道变化 | `32×32` 输出 | `64×64` 输出 |
|---|---|---|---|---|
| `features.0` | Stem `Conv3x3(s=2, p=1)-BN-ReLU6` | `3 → 32` | `[N, 32, 16, 16]` | `[N, 32, 32, 32]` |
| `features.1` | `(1, 16, 1, 1)` | `32 → 16` | `[N, 16, 16, 16]` | `[N, 16, 32, 32]` |
| `features.2..3` | `(6, 24, 2, 2)` | `16 → 24` | `[N, 24, 8, 8]` | `[N, 24, 16, 16]` |
| `features.4..6` | `(6, 32, 3, 2)` | `24 → 32` | `[N, 32, 4, 4]` | `[N, 32, 8, 8]` |
| `features.7..10` | `(6, 64, 4, 2)` | `32 → 64` | `[N, 64, 2, 2]` | `[N, 64, 4, 4]` |
| `features.11..13` | `(6, 96, 3, 1)` | `64 → 96` | `[N, 96, 2, 2]` | `[N, 96, 4, 4]` |
| `features.14..16` | `(6, 160, 3, 2)` | `96 → 160` | `[N, 160, 1, 1]` | `[N, 160, 2, 2]` |
| `features.17` | `(6, 320, 1, 1)` | `160 → 320` | `[N, 320, 1, 1]` | `[N, 320, 2, 2]` |
| `features.18` | Head `Conv1x1(s=1)-BN-ReLU6` | `320 → 1280` | `[N, 1280, 1, 1]` | `[N, 1280, 2, 2]` |
| `avgpool` / `flatten` / `classifier` | `GAP(1)` → `Flatten(1)` → `Identity` → `Linear(1280→10)` | `1280 → 10` | `[N, 10]` | `[N, 10]` |

初始化方面，`Conv2d` 使用与 PyTorch 一致的 $U(-1/\sqrt{\text{fan\_in}}, 1/\sqrt{\text{fan\_in}})$，`BatchNorm2d` 默认 `weight=1, bias=0, running_mean=0, running_var=1, num_batches_tracked=0`，ResNet-18 对 `BasicBlock` 末端 `bn2.weight` 置零。实现时踩过一个坑：仓库现有的 `nn::init::Uniform` 在 OpenMP 并行块里用了固定线程种子 `42 + omp_get_thread_num()`，在多核机器上会导致不同卷积层初始化出高度相关的权重，当时 MobileNetV2 训满 20 epoch 精度只有 64.66%。我们在 `Conv2d::ResetParameters()` 里改用基于 `std::atomic<uint32_t>` 递增种子的独立顺序填充（不动上游 `init.cc`），修复后精度稳定在 76.6% 以上。

## 1.4 BatchNorm 状态管理与 Checkpoint

在 `infini_train/include/nn/modules/module.h` 和 `src/nn/modules/module.cc` 中加入了递归 `Module::train(bool)`、`eval()`、`is_training()` 以及 `RegisterBuffer()`。`buffers_` 会跟随 `StateDict()`、`LoadStateDict()`、`BuildShardedStateDict()` 和 `To(device)`，但不进入 `Parameters()`，保证优化器不会更新或衰减 BN 统计量。同时顺手修了 `Sequential::Forward()` 里用 `const_cast` 原地改动调用方 `input_tensors` 的问题。

对于 `num_batches_tracked`，如果在每个训练步直接更新 GPU 上的标量 buffer 会多一次小 kernel 或同步。`BatchNorm2d` 改为在 host 侧维护增量计数 `pending_batches_tracked_`，训练前向只做 host 自增；等到调用 `StateDict()` 或 `BuildShardedStateDict()` 时再把设备端当前值读回、加上增量后写回并清零。用增量而不是绝对值，能避免从 Checkpoint 恢复后继续训练时把原计数覆盖归零的问题。

Checkpoint 保存与规划（`checkpoint.cc`、`save_planner.cc`）把原先写死 `Adam` 键前缀的判断泛化成了 `IsOptimizerStateKey` / `IsOptimizerStepKey`，统一支持 `SGD` 和 `Adam`。每次保存的目录（如 `epoch_002/`）包含 `rank_XXXXXX/model.ckpt`（参数与 BN buffers）、`rank_XXXXXX/optimizer.ckpt`（SGD 动量和步数）、`lr_scheduler.ckpt`、`trainer_state.json`、`metadata.json` 以及数据增强 `std::mt19937` 的完整流状态（单卡为 `rng_state.dat`，多卡按 rank 保存 `rng_state_rank_XXXXXX.dat`）。配合每 epoch 用 `seed + epoch` 重设 `DataLoader` 种子，断点续训可以做到与连续训练逐元素一致。

## 1.5 DDP 适配、非连续输入与混合精度 / Profiling

### 多卡 DDP

复用框架已有的 `DistributedDataParallel`、`ProcessGroupFactory` 和 `infini_run` 启动器，在 `example/cifar10/main.cc` 与 `precision_check.cc` 里接入了 ResNet-18 和 MobileNetV2 的多卡训练。多进程启动后，先由 rank 0 广播全部参数和 BN buffers；梯度同步只挂在 `Parameters()` 上，BN 统计量在各卡本地更新（与 PyTorch 默认 DDP 一致）；反向结束后调用 `FinalizeModelGrads()` 再执行 `optimizer->Step()`。测试集评估直接调底层的 `base_model`，防止无反向阶段触发 `Reducer::PrepareForBackward()`。

为了让 CIFAR-10（50,000 样本，`global_bs = 128`）在多卡下不丢末尾 80 个样本，给 `DistributedDataLoader` 增加了 `drop_last = false` 分片模式：各 rank 按相同 `seed + epoch` 生成同一份全局排列，完整步每 rank 消费 `B` 个样本；剩余 `rem = N % (B * W)` 若 `rem >= W` 则均分为最后 1 个小 batch，否则均分并入最后 1 个完整 batch，确保所有 rank 步数一致（不卡 NCCL allreduce），同时满足 $\bigcup_r S_r = \{0,\dots,N-1\}$ 且无重叠。命令行提供 `--dump_indices` 输出每 rank 消费的索引用于核验。

另外，在 RTX 5090（`sm_120`）上实测容器自带的 `NCCL 2.25.1` 会在多卡 kernel 启动时报 `ncclMaxSharedMem 82240 exceeds maxSharedMem 79856`，将运行时 `libnccl.so.2` 升级为官方 CUDA 12 的 `NCCL 2.26.5`（`>= 2.26.2`）后恢复正常。

### 非连续输入与构建配置

非连续输入检查统一放在 `infini_train/src/autograd/vision.cc` 的 `EnsureContiguous()` 中，所有视觉算子在 `Forward`、`SetupContext`、`Backward` 入口都经过该函数；如果输入 `!IsContiguous()` 就先调用 `Contiguous()` 转为连续内存，再进后端 kernel，后端不各自重复判断。目前框架的 `Tensor` 还没有实现 stride/view（`infini_train/src/tensor.cc:500` 中 `IsContiguous()` 恒为 `true`），这一层入口为后续扩展留好了位置。

构建方面，`CMakeLists.txt` 改为允许外部通过 `-DCMAKE_CUDA_ARCHITECTURES` 指定目标架构（未指定时保留默认 `"75;80;90"`），在 RTX 5090 上传 `120` 直接编译原生 `sm_120` SASS。

### 混合精度（BF16 / FP16 + `GradScaler`）与 Profiling

在 `autocast.h` 中将 `"Conv2d"` 注册为 `CastPolicy::kLowerPrecision`，与 `"Linear"` 一致；主权重、SGD 动量、`BatchNorm2d` 参数/统计量和 `CrossEntropyLoss` 保持 FP32。因为 `BatchNorm2d` 可直接读写低精度激活，`Conv-BN-ReLU-Add` 主干全程保持 16-bit，每步只需转换卷积权重与分类头入口（ResNet-18 每步 25 次 `Cast`，MobileNetV2 57 次），显著降低激活显存。反向入口通过 `MatchDtype()` 处理混合精度边界，卷积权重和偏置反向核直接产出 FP32 梯度。

FP16 动态损失缩放封装在 `infini_train/include/grad_scaler.h` 和 `src/grad_scaler.cc`（`infini_train::GradScaler`），配套在 `accumulate_grad.cc/.cu` 中注册了 CPU / CUDA `UnscaleAndCheckInf` 核，单遍反缩放并标记 `NaN`/`Inf`。多卡模式下先完成梯度 allreduce，再对各 rank 的 `found_inf` 标志做 `AllReduce(MAX)`，任一 rank 溢出时全部 rank 同步跳过更新并衰减 `scale`。Profiling 通过 `#ifdef PROFILE_MODE` 接入了仓库现有的 `Profiler::Instance()`，传 `--profile_report=<path>` 即可导出逐算子 Host/Device 耗时与峰值显存。

---

# 二、对齐性与行为分析

## 2.1 参考框架与 PyTorch 语义对应

接口参数顺序和语义主要参考 PyTorch `torch.nn` 与 `torch.optim.SGD`，网络结构与命名参考 `torchvision.models.resnet` 和 `torchvision.models.mobilenetv2`：

| 组件 | PyTorch 参考 | InfiniTrain 实现 | 对齐情况 |
|---|---|---|---|
| `Conv2d` | 标准 / 分组 / Depthwise / `1x1`，支持标量或二元组 `k/s/p` | `nn::Conv2d` 同签名 | 一致（`dilation=1`） |
| `BatchNorm2d` | 训练态有偏归一化 + 无偏 `running_var`；eval 用 running stats；维护 `num_batches_tracked` | `nn::BatchNorm2d` + FP32 内循环与块级 FP64 归约（CUDA）/ 两遍 FP64（CPU）+ 延迟增量回写 | 一致 |
| `ReLU` / `ReLU6` | 激活与端点零梯度 | `nn::ReLU` / `nn::ReLU6` | 一致 |
| `MaxPool2d` | `stride` 默认等于 `kernel_size`，保存 argmax 反传 | `nn::MaxPool2d` 同默认规则 | 基本一致（无 `ceil_mode`） |
| `AdaptiveAvgPool2d` | 动态区间 `floor(i*H/OH)..ceil((i+1)*H/OH)` 均值 | `nn::AdaptiveAvgPool2d` 同公式 | 一致 |
| `Flatten` | 合并 `[start_dim, end_dim]` | 委托 `Tensor::Flatten` | 一致 |
| `SGD` | 先 weight decay 后 momentum（首步克隆）/ dampening / nesterov | `optimizers::SGD` 同公式与状态字典 | 一致 |
| `Module` 状态 | 递归 `train()`/`eval()`，buffer 与 parameter 分离 | 同语义与遍历顺序 | 一致 |
| 混合精度 | `torch.amp.autocast` + `torch.amp.GradScaler` | `AutocastGuard` + `infini_train::GradScaler`（含 DDP 溢出同步） | 核心语义一致 |

## 2.2 未完全对齐项（MVP 边界）

1. `Conv2d` 目前固定 `dilation = 1` 且仅支持零填充，不支持非零 padding mode（`reflect`/`replicate`/`circular`）、`padding="same"` 及 1D/3D 卷积（构造时由 `CHECK_EQ(dilation, 1)` 拦截）。
2. `MaxPool2d` 不支持 `ceil_mode = true`、`dilation > 1` 和双输出返回 `indices`（由 `CHECK(!ceil_mode_)` 拦截）。
3. 未实现跨卡同步 `SyncBatchNorm`，DDP 下各卡维护本地 BN 统计量。
4. 通用非连续 stride/view 依赖框架 `Tensor` 层后续改造，当前仅在 Autograd 入口预留了 `EnsureContiguous()`。
5. MobileNetV2 分类头 `classifier[0]` 在 `torchvision` 中是 `Dropout(p=0.2)`，这里用 `Identity` 占位以保持键名一致并保证确定性数值对齐。

## 2.3 深层网络 FP32 梯度差异根因分析

在 16 组完整数值对齐测试（见 3.2 节）中，正常 batch 下的前向 logits、首步 loss、BN 运行统计量和多步 loss 均满足阈值，单样本 `resnet18 b=1` 全部 6 项在 $10^{-6}$ 量级通过。但在非零初始化残差的大 batch（`b=8` / `128`）深层网络里，反向梯度 `relative_l2` 会出现 $10^{-4}\text{–}5\times 10^{-3}$ 级波动，原因主要有两方面。

第一是 ReLU / ReLU6 在零点处的极少数阶跃翻转。FP32 下不同 GEMM 实现（cuBLAS、cuDNN 隐式 GEMM、Eigen、oneDNN）的累加顺序不同，在 BN 输出端引入约 $10^{-6}$ 的舍入差。由于 BN 将特征分布拉到 0 附近，几千万个元素里总有不到百万分之几的值落在 $|z| < 10^{-6}$ 附近且符号相反，导致激活导数发生 $0 \leftrightarrow 1$ 跳变并经深层反向传播放大。为了确认这不是算子 bug，我们在同一台机器上关掉 TF32（`allow_tf32 = False`），测了 PyTorch 自身 CPU 后端和 PyTorch 自身 CUDA 后端之间的差异：

| 模型与 Batch (`32×32`) | 对比双方 | Forward Logits `max_abs` | BN 跨零翻转数 / 总元素数 | 梯度 `relative_l2` |
|---|---|---|---|---|
| ResNet-18 (`b=8`) | PyTorch CPU vs PyTorch CUDA | `7.90e-6` | `14 / 4,915,200` (2.85 ppm) | `7.11e-3` |
| ResNet-18 (`b=8`) | InfiniTrain CPU / CUDA vs PyTorch | `2.01e-6` / `9.54e-6` | - | `4.16e-4` / `7.11e-3` |
| ResNet-18 (`b=128`) | PyTorch CPU vs PyTorch CUDA | `8.29e-6` | `52 / 78,643,200` (0.66 ppm) | `3.11e-3` |
| ResNet-18 (`b=128`) | InfiniTrain CPU / CUDA vs PyTorch | `2.19e-6` / `8.20e-6` | - | `2.86e-3` / `2.95e-3` |
| MobileNetV2 (`b=8`) | PyTorch CPU vs PyTorch CUDA | `5.93e-5` | `2 / 1,090,304` (1.83 ppm) | `2.13e-3` |
| MobileNetV2 (`b=8`) | InfiniTrain CUDA vs PyTorch CUDA | `4.08e-5` | - | `8.04e-5` |
| MobileNetV2 (`b=128`) | PyTorch CPU vs PyTorch CUDA | `2.38e-5` | `8 / 17,444,864` (0.46 ppm) | `5.76e-3` |
| MobileNetV2 (`b=128`) | InfiniTrain CPU / CUDA vs PyTorch | `2.44e-5` / `2.12e-5` | - | `5.81e-3` / `5.10e-3` |

在 `b=128` 基准下，InfiniTrain 与 PyTorch 的梯度相对误差不高于 PyTorch 自身 CPU 与 CUDA 之间的差异，且中位误差 `p50_abs` 为 `4.08e-8 ~ 2.78e-7`、`p90_abs` 为 `3.39e-6 ~ 2.31e-5`，误差高度集中在极少数临界零点。启用与实际训练一致的 `zero_init_residual = true`（`model_config.json` 默认值）后，ResNet-18 在 `b=1` 和 `b=128` 上全部 6 项都在 $10^{-7}$ 量级直接通过（见 3.2.3 节）。

第二是 MobileNetV2 在 `b=1` 下的小样本 BN 放大。MobileNetV2 有 5 次 `stride=2` 下采样（总倍率 32×），`32×32` 输入在深层会缩到 `1×1`（`b=1` 时 $m=1$，PyTorch 本身不支持训练态 $m=1$）；即使把输入放大到 `64×64`，深层也只有 `2×2`（$m=4$），极小样本下的方差估计对 $10^{-6}$ 级舍入很敏感，经 52 层反向链传播后 `rel_l2` 放大到约 `0.12–0.13`。批量增加到 `b=8` 或 `128` 后即恢复正常。

## 2.4 后续可扩展方向

结合 3.6 节 Profiling 结果，后续收益最明确的几个方向是：把 `SgdAccumulateGrad` 和 `UnscaleAndCheckInf` 做成 multi-tensor 融合核，消掉 MobileNetV2 单步 158 次独立优化器 kernel 启动开销（占 Host 总时间 14%–15%）；引入 Implicit GEMM 或 Conv+BN+ReLU 融合及 CUDA Graph，降低 ResNet-18 的显式 `Im2Col`/`Col2Im` 读写和轻量网络发射延迟；补充 `SyncBatchNorm` 和 4–8 卡扩展；CPU 端开启 `-march=native`（AVX2/AVX-512）或对接 oneDNN 改善 ResNet-18 CPU 吞吐。

---

# 三、测试与性能报告

## 3.1 单元测试、基线回归与代码检查

新增了 `tests/vision/test_vision_ops.cc`（19 项参数化用例）和 `tests/dataloader/test_dataloader.cc`（无重叠全量分片用例）。`VisionOpsTest` 覆盖卷积与池化（标准、分组、多样本、Depthwise `3x3` + Pointwise `1x1`、CUDA/CPU 跨形状校验、`MaxPool2d`、`AdaptiveAvgPool2d`）、BatchNorm 与模块状态（train/eval 切换、`num_batches_tracked` 跨 load 持久化、大批量多块/单块双路径、`ReLU`/`ReLU6` 边界、`Sequential` 输入保护、buffer 与 parameter 分离），以及优化器和混合精度（`SGD` 全选项、`GradScaler` 溢出恢复、`Autocast` BF16/FP16 前反向）。

遵循仓库 `docs/code_quality/` 规范与 CI 配置，全仓库回归及静态检查结果如下：

| 检查项 | 执行方式 | 结果 | 备注 |
|---|---|---|---|
| `VisionOpsTest` | `ctest -R VisionOpsTest` | CPU 16 pass / 3 auto-skip；CUDA 19/19 pass | 跳过项为 CUDA 专项交叉测试 |
| CPU-only `ctest` | `OMP_NUM_THREADS=4 ctest -L cpu` | 330 / 330 pass | 21 项加速卡用例自动 skip |
| CUDA `ctest`（2× RTX 5090） | `OMP_NUM_THREADS=4 ctest -L cuda` | 26 / 26 pass | 含 `gpt2`/`llama3`/`mnist` 及多卡 `ContextParallelCUDA` |
| 基线目标编译 | CPU-only / CUDA / `PROFILE_MODE=ON` | 全部通过 | `gpt2`、`llama3`、`mnist`、`cifar10`、`cifar10_precision_check`、`infini_run` |
| 代码格式 | `clang-format-16` + `Black` | 0 违规 | 356 个 C/C++/CUDA 文件 + 12 个 Python 文件 |
| 静态分析 | `run-clang-tidy-18` + `InfiniTrainTidy.so` | 0 diagnostics | 212 条编译命令（CPU-only 数据库） |
| 头文件检查 | `iwyu_tool`（Clang 17）+ `scripts/iwyu.imp` | 0 violations | 187 个翻译单元（CPU-only 数据库） |

## 3.2 PyTorch 数值对齐结果

对比条件：PyTorch `2.6.0a0`（FP32，CUDA 下关闭 TF32），初始权重由 PyTorch 导出并由 InfiniTrain 无转换加载，相同输入和标签下用 `SGD(lr=0.01, momentum=0.9, weight_decay=5e-4)` 跑 3 步，并单独核对 `eval()` 前向输出。

### 3.2.1 16 组矩阵汇总（默认非零初始化）

| 配置 (`model-dev-bs-res`) | Eval Logits `max_abs` | Train Logits `max_abs` / `rel_l2` | Loss `max_abs` | Gradients `rel_l2` | Opt Step `max_abs` | BN Stats `max_abs` | 3-Step Loss 最大相对偏差 | 说明 |
|---|---|---|---|---|---|---|---|---|
| `resnet18-cpu-b1-r32` | `5.96e-7` | `8.34e-7` / `9.36e-7` | `2.38e-7` | `3.51e-6` | `9.54e-7` | `9.54e-7` | `4.20e-5` | 全部达标 |
| `resnet18-cuda-b1-r32` | `3.81e-6` | `1.49e-6` / `2.24e-6` | `9.54e-7` | `9.20e-6` | `1.91e-6` | `1.91e-6` | `4.20e-5` | 全部达标 |
| `resnet18-cpu-b8-r32` | `1.55e-6` | `2.01e-6` / `1.74e-6` | `2.38e-7` | `4.16e-4` | `3.14e-6` | `2.38e-7` | `8.02e-5` | ReLU 零点翻转 |
| `resnet18-cuda-b8-r32` | `2.26e-6` | `9.54e-6` / `7.57e-6` | `4.77e-7` | `7.11e-3` | `2.53e-5` | `9.54e-7` | `2.33e-4` | 与 PyTorch 自对比一致 |
| `resnet18-cpu-b128-r32` | `2.86e-6` | `2.19e-6` / `1.65e-6` | `4.77e-7` | `2.86e-3` | `3.34e-6` | `1.19e-7` | `4.25e-7` | 梯度低于 PyTorch 自对比 (`3.11e-3`) |
| `resnet18-cuda-b128-r32` | `6.44e-6` | `8.20e-6` / `5.86e-6` | `0.00e+0` | `2.95e-3` | `3.14e-6` | `2.38e-7` | `2.66e-6` | 梯度低于 PyTorch 自对比 (`3.11e-3`) |
| `resnet18-cpu-b8-r64` | `2.50e-6` | `1.13e-6` / `9.51e-7` | `2.38e-7` | `5.92e-4` | `2.07e-6` | `2.38e-7` | `2.07e-5` | ReLU 零点翻转 |
| `resnet18-cuda-b8-r64` | `2.09e-6` | `3.73e-6` / `3.65e-6` | `0.00e+0` | `5.34e-3` | `1.56e-5` | `5.96e-7` | `5.44e-5` | ReLU 零点翻转 |
| `mobilenetv2-cpu-b1-r64` | `0.00e+0` | `2.28e-4` / `5.40e-4` | `1.14e-4` | `1.32e-1` | `7.07e-1` | `1.26e-3` | `2.07e-2` | 深层 `2×2` ($m=4$) BN 敏感 |
| `mobilenetv2-cuda-b1-r64` | `0.00e+0` | `2.12e-4` / `5.21e-4` | `4.03e-5` | `1.24e-1` | `6.46e-1` | `1.11e-3` | `4.65e-2` | 同上 |
| `mobilenetv2-cpu-b8-r32` | `0.00e+0` | `4.38e-5` / `4.13e-5` | `2.38e-7` | `1.69e-2` | `1.21e-2` | `2.40e-5` | `9.50e-2` | 深层 `1×1` ($m=8$) + ReLU6 翻转 |
| `mobilenetv2-cuda-b8-r32` | `0.00e+0` | `4.08e-5` / `4.43e-5` | `5.72e-6` | `8.04e-5` | `3.96e-5` | `2.32e-5` | `3.07e-2` | 前向/Loss/梯度均达标 |
| `mobilenetv2-cpu-b128-r32` | `0.00e+0` | `2.44e-5` / `1.76e-5` | `9.54e-7` | `5.81e-3` | `3.27e-4` | `2.50e-6` | `4.46e-3` | 与 PyTorch 自对比 (`5.76e-3`) 持平 |
| `mobilenetv2-cuda-b128-r32` | `9.31e-10` | `2.12e-5` / `1.47e-5` | `0.00e+0` | `5.10e-3` | `3.08e-4` | `1.67e-6` | `6.06e-3` | 梯度低于 PyTorch 自对比 (`5.76e-3`) |
| `mobilenetv2-cpu-b8-r64` | `0.00e+0` | `1.18e-5` / `1.38e-5` | `9.54e-7` | `4.88e-3` | `5.29e-4` | `6.91e-6` | `5.19e-2` | ReLU6 零点翻转 |
| `mobilenetv2-cuda-b8-r64` | `0.00e+0` | `1.03e-5` / `1.23e-5` | `9.54e-7` | `2.38e-4` | `3.10e-5` | `5.36e-6` | `1.32e-1` | 前向/Loss/梯度/BN 达标 |

注：MobileNetV2 初始随机权重下 `eval_logits` 误差为 `0.0`（或 `9.31e-10`），是因为 52 层 `Conv-BN-ReLU6` 在初始 `running_mean=0, running_var=1` 连乘后输出幅值接近 0；在训练态及训练后 Checkpoint 评估中均为正常非零输出且对齐。

### 3.2.2 基准配置误差分位数分布（`b=128, 32×32` 及 `b=1` 对照）

| 配置与对比项 | 元素数 | `max_abs` | `mean_abs` | `p50_abs` | `p90_abs` | `p99_abs` | `relative_l2` |
|---|---:|---|---|---|---|---|---|
| `resnet18-cuda-b1-r32` / `eval_logits` | 10 | `3.815e-6` | `1.353e-6` | `9.537e-7` | `2.849e-6` | `3.718e-6` | `1.697e-6` |
| `resnet18-cuda-b1-r32` / `gradients` | 11,173,962 | `7.153e-6` | `3.922e-8` | `2.189e-8` | `8.708e-8` | `2.859e-7` | `9.197e-6` |
| `resnet18-cpu-b128-r32` / `logits` (train) | 1,280 | `2.190e-6` | `5.492e-7` | `4.768e-7` | `1.132e-6` | `1.761e-6` | `1.654e-6` |
| `resnet18-cpu-b128-r32` / `gradients` | 11,173,962 | `3.339e-4` | `1.184e-6` | `1.915e-7` | `2.961e-6` | `1.462e-5` | `2.860e-3` |
| `resnet18-cpu-b128-r32` / `opt_step` | 11,183,582 | `3.339e-6` | `1.183e-8` | `1.863e-9` | `2.980e-8` | `1.453e-7` | `9.082e-7` |
| `resnet18-cpu-b128-r32` / `bn_stats` | 9,620 | `1.192e-7` | `6.458e-9` | `0.000e+0` | `1.024e-8` | `1.192e-7` | `2.908e-8` |
| `resnet18-cuda-b128-r32` / `logits` (train) | 1,280 | `8.196e-6` | `1.954e-6` | `1.665e-6` | `4.053e-6` | `6.497e-6` | `5.864e-6` |
| `resnet18-cuda-b128-r32` / `gradients` | 11,173,962 | `3.137e-4` | `1.329e-6` | `2.783e-7` | `3.388e-6` | `1.539e-5` | `2.947e-3` |
| `resnet18-cuda-b128-r32` / `opt_step` | 11,183,582 | `3.137e-6` | `1.329e-8` | `3.260e-9` | `3.353e-8` | `1.537e-7` | `9.358e-7` |
| `resnet18-cuda-b128-r32` / `bn_stats` | 9,620 | `2.384e-7` | `1.715e-8` | `3.725e-9` | `5.960e-8` | `1.192e-7` | `4.869e-8` |
| `mobilenetv2-cpu-b128-r32` / `logits` (train) | 1,280 | `2.441e-5` | `5.355e-6` | `4.336e-6` | `1.107e-5` | `1.934e-5` | `1.755e-5` |
| `mobilenetv2-cpu-b128-r32` / `gradients` | 2,236,682 | `3.274e-2` | `2.289e-5` | `3.177e-7` | `2.396e-5` | `3.728e-4` | `5.814e-3` |
| `mobilenetv2-cpu-b128-r32` / `bn_stats` | 34,164 | `2.503e-6` | `2.820e-8` | `2.328e-10` | `7.078e-8` | `4.768e-7` | `1.476e-7` |
| `mobilenetv2-cuda-b128-r32` / `logits` (train) | 1,280 | `2.116e-5` | `4.526e-6` | `3.815e-6` | `9.359e-6` | `1.527e-5` | `1.471e-5` |
| `mobilenetv2-cuda-b128-r32` / `gradients` | 2,236,682 | `3.079e-2` | `2.147e-5` | `4.075e-8` | `2.306e-5` | `3.663e-4` | `5.099e-3` |
| `mobilenetv2-cuda-b128-r32` / `bn_stats` | 34,164 | `1.669e-6` | `2.359e-8` | `1.746e-10` | `5.960e-8` | `3.576e-7` | `1.206e-7` |

### 3.2.3 共享 `model_config.json`（`zero_init_residual = true`）复验

在最终版 CUDA kernel 与共享配置下对核心 CUDA 场景重新核验：

| 配置 | Eval Logits `max_abs` | Train Logits `max_abs` / `rel_l2` | Loss `max_abs` | Gradients `max_abs` / `rel_l2` | Opt Step `max_abs` | BN Stats `max_abs` | 3-Step Loss 最大相对偏差 | 结果 |
|---|---|---|---|---|---|---|---|---|
| `resnet18-cuda-b1-r32` | `2.24e-8` | `1.04e-7` / `2.42e-7` | `0.0` | `1.79e-7` / `2.31e-7` | `8.74e-7` | `8.74e-7` | `2.71e-7` | 全项通过 |
| `resnet18-cuda-b128-r32` | `1.12e-7` | `3.87e-7` / `4.68e-7` | `0.0` | `2.72e-8` / `3.34e-7` | `1.19e-7` | `1.19e-7` | `1.04e-7` | 全项通过 |
| `mobilenetv2-cuda-b128-r32` | `9.31e-10` | `2.10e-5` / `1.46e-5` | `4.77e-7` | `3.37e-2` / `6.23e-3` | `3.37e-4` | `1.67e-6` | `1.07e-2` | 与优化前一致 |

## 3.3 Checkpoint 断点续训与双卡 DDP 校验

对单卡 CUDA/CPU 与双卡 DDP 均做了“连续训练 4 epoch vs 从 `epoch_002` 加载续训 epoch 2–3 + `--eval_only` 独立评估”对比：

| 验证配置 | `--eval_only`（加载 `epoch_002`）vs 连续 epoch 1 | 续训 epoch 2 / 3 精度 | `model.ckpt`（含 BN） | `optimizer.ckpt` | 调度器 / RNG / `trainer_state` |
|---|---|---|---|---|---|
| `resnet18-cuda`（391 batch/ep） | `loss 1.06535 / acc 0.6227` 一致 | ep2 `0.7492`、ep3 `0.7835` 重合 | `max_abs = 0.0`（122 keys） | `max_abs = 0.0`（63 keys） | 字节级一致 |
| `mobilenetv2-cuda`（391 batch/ep） | `loss 1.94084 / acc 0.2409` 一致 | ep2 `0.3058`、ep3 `0.3156` 重合 | `max_abs = 0.0`（314 keys） | `max_abs = 0.0`（159 keys） | 字节级一致 |
| `mobilenetv2-cpu`（`limit_batches=12`） | `loss 2.59309 / acc 0.0845` 一致 | ep2 `0.1226`、ep3 `0.1372` 重合 | `max_abs = 0.0`（314 keys） | `max_abs = 0.0`（159 keys） | 字节级一致 |
| `resnet18` 2-GPU DDP + 单卡 `--eval_only` | 单卡加载双卡 `epoch_002`：`0.96316 / 0.6599` 一致 | ep2 `0.7211`、ep3 `0.7817` 重合 | `max_abs = 0.0`（122 keys） | `max_abs = 0.0`（63 keys） | 字节级一致（含各 rank RNG） |

双卡 DDP 梯度同步与分片校验（`scripts/precision_check/cifar10_ddp_verify.py`，2× RTX 5090，NCCL 2.26.5）：在 `per_rank_bs = 16`、FP32 下，对 ResNet-18（62 梯度 / 122 state keys）与 MobileNetV2（158 梯度 / 314 state keys）分别测试了同输入 vs 单卡参考、分片输入 `[A|B]` vs `0.5 * (g_A + g_B)`，以及 rank 0 vs rank 1 一致性，全部误差均为 `max_abs = 0.0`（反向核无非确定性 `atomicAdd`，2-rank 求和除 2 只改 IEEE-754 指数位）。数据分片方面，`per_rank_bs = 64`（`global_bs = 128`, `drop_last = false`）下两个模型 epoch 0 均消费 `Rank 0: 25,000` + `Rank 1: 25,000` 样本，交集为 0，并集精确覆盖 `{0..49999}`（`seed = 0` 时 Rank 0 索引起止 `[19709, 26967, ..., 24665]`，Rank 1 `[35006, 10551, ..., 34656]`）。

## 3.4 CIFAR-10 20-Epoch 端到端训练结果

所有实验采用统一基准超参数：`global_bs = 128`（双卡每卡 64）、`epoch = 20`、`3 × 32 × 32`、标准数据增强（`RandomCrop(32, padding=4)` + `RandomHorizontalFlip(0.5)` + CIFAR-10 通道归一化）、`SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)` + 逐 iteration cosine 衰减、`seed = 0`。FP16 开启 `GradScaler(init_loss_scale=65536, growth_interval=2000)`。

```mermaid
xychart-beta
    title "CIFAR-10 20-Epoch Test Accuracy (1x RTX 5090, FP32, bs=128)"
    x-axis "Epoch" [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    y-axis "Test Accuracy (%)" 20 --> 100
    line "ResNet-18 (final 92.29%)" [41.52, 59.43, 65.49, 73.04, 76.37, 79.32, 78.93, 79.68, 82.44, 83.07, 84.88, 85.50, 87.79, 88.88, 90.05, 91.12, 91.75, 91.95, 92.32, 92.29]
    line "MobileNetV2 (final 76.60%)" [23.58, 33.40, 37.00, 41.86, 40.78, 45.03, 51.22, 53.94, 57.77, 61.15, 57.26, 61.01, 67.98, 69.00, 69.20, 73.51, 75.08, 75.86, 76.52, 76.60]
```

```mermaid
xychart-beta
    title "CIFAR-10 20-Epoch Test Accuracy (2x RTX 5090 DDP, FP32, global_bs=128)"
    x-axis "Epoch" [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    y-axis "Test Accuracy (%)" 20 --> 100
    line "ResNet-18 2-GPU DDP (final 92.41%)" [49.68, 62.92, 67.78, 70.73, 78.62, 79.21, 79.53, 80.99, 82.43, 84.73, 86.26, 87.54, 86.54, 88.28, 90.81, 91.36, 91.77, 92.23, 92.38, 92.41]
    line "MobileNetV2 2-GPU DDP (final 76.35%)" [25.86, 34.41, 37.13, 41.65, 41.33, 43.76, 46.51, 55.05, 57.84, 60.15, 58.41, 66.27, 66.39, 67.21, 71.87, 73.15, 74.65, 76.08, 76.63, 76.35]
```

```mermaid
xychart-beta
    title "CIFAR-10 20-Epoch Test Accuracy (BF16 / FP16, global_bs=128)"
    x-axis "Epoch" [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    y-axis "Test Accuracy (%)" 20 --> 100
    line "ResNet-18 1-GPU BF16 (92.61%)" [42.96, 61.46, 67.94, 73.85, 76.97, 81.10, 80.57, 83.17, 82.01, 84.70, 85.81, 86.17, 87.38, 89.05, 90.34, 91.00, 91.84, 92.34, 92.63, 92.61]
    line "ResNet-18 1-GPU FP16 (92.40%)" [46.33, 59.64, 66.91, 72.84, 77.40, 77.69, 81.79, 81.26, 82.59, 85.46, 84.31, 86.83, 87.13, 89.24, 90.02, 90.75, 91.48, 92.04, 92.41, 92.40]
    line "ResNet-18 2-GPU BF16 (92.18%)" [46.79, 64.53, 66.66, 74.95, 76.93, 79.94, 81.03, 80.46, 78.59, 83.89, 85.71, 87.26, 86.65, 88.79, 90.30, 91.40, 91.56, 92.11, 92.12, 92.18]
    line "MobileNetV2 1-GPU BF16 (79.50%)" [25.67, 31.78, 38.39, 43.04, 49.06, 49.37, 55.50, 60.00, 63.16, 55.87, 56.38, 68.40, 71.76, 72.40, 73.68, 76.10, 77.61, 79.20, 79.57, 79.50]
    line "MobileNetV2 1-GPU FP16 (78.70%)" [28.57, 33.94, 39.88, 44.15, 48.63, 54.62, 56.02, 54.73, 62.99, 61.37, 64.98, 65.38, 71.26, 72.79, 73.44, 76.24, 77.88, 77.93, 78.86, 78.70]
```

全部 11 组 20-epoch 训练结果汇总如下：

| 配置（`global_bs=128`, 20 Epoch） | 精度 | Ep0 / Ep9 / Ep19 Test Acc | 末轮 Train / Test Loss | 总耗时（均值吞吐） | 每卡峰值显存 (Alloc / Res) | 备注 |
|---|---|---|---:|---:|---:|---|
| ResNet-18 1-GPU (`bs=128`) | FP32 | 41.52% / 83.07% / 92.29% | 0.0607 / 0.2424 | 223.4 s (4,475 sps)* | 1,013 / 1,632 MB | 峰值 92.32% |
| ResNet-18 1-GPU (`bs=128`) | BF16 | 42.96% / 84.70% / 92.61% | 0.0515 / 0.2447 | 71.5 s (13,990 sps) | 572 / 992 MB | 显存 -43.5% |
| ResNet-18 1-GPU (`bs=128`) | FP16 | 46.33% / 85.46% / 92.40% | 0.0659 / 0.2476 | 77.6 s (12,885 sps) | 572 / 960 MB | `scale=524,288`，0 溢出 |
| ResNet-18 2-GPU DDP (`bs=64`) | FP32 | 49.68% / 84.73% / 92.41% | 0.0802 / 0.2420 | 124.2 s (8,050 sps)* | 579 / 864 MB | 耗时缩短 44.4% |
| ResNet-18 2-GPU DDP (`bs=64`) | BF16 | 46.79% / 83.89% / 92.18% | 0.0761 / 0.2491 | 51.2 s (19,512 sps) | 380 / 544 MB | 显存 -34.4% |
| ResNet-18 2-GPU DDP (`bs=64`) | FP16 | 49.52% / 82.11% / 92.27% | 0.0719 / 0.2576 | 55.0 s (18,195 sps) | 380 / 544 MB | `scale=524,288`，0 溢出 |
| MobileNetV2 1-GPU (`bs=128`) | FP32 | 23.58% / 61.15% / 76.60% | 0.7284 / 0.6699 | 42.1 s (23,759 sps)* | 214 / 256 MB | 门槛 70% |
| MobileNetV2 1-GPU (`bs=128`) | BF16 | 25.67% / 55.87% / 79.50% | 0.6083 / 0.5969 | 41.8 s (23,941 sps) | 122 / 160 MB | 较 FP32 +2.90 pp |
| MobileNetV2 1-GPU (`bs=128`) | FP16 | 28.57% / 61.37% / 78.70% | 0.6508 / 0.6155 | 45.3 s (22,056 sps) | 122 / 160 MB | 早期 8 次溢出自动恢复，`scale=2,048` |
| MobileNetV2 2-GPU DDP (`bs=64`) | FP32 | 25.86% / 60.15% / 76.35% | 0.7660 / 0.6818 | 46.1 s (21,668 sps)* | 124 / 128 MB | epoch 18 峰值 76.63% |
| MobileNetV2 2-GPU DDP (`bs=64`) | BF16 | 23.16% / 53.67% / 71.05% | 0.9103 / 0.8222 | 44.2 s (22,624 sps) | 81 / 96 MB | 小本地 BN 批量 + BF16 略慢于 `bs=128` |

注：标 `*` 的 4 组 FP32 20-epoch 训练在完成 Packed GEMM 与 Depthwise 专核后跑完；此后又做了混合纯 FP32 BN、共享内存 `3x3` Im2Col 和 1D 小平面 Pack 优化，优化后的最终 FP32 吞吐（单卡 ResNet-18 6,196 sps、双卡 10,508 sps）见下一节统一基准数据。

## 3.5 吞吐、耗时与显存对标（vs PyTorch）

测量口径（`scripts/precision_check/cifar10_benchmark.py`）：CUDA 端 InfiniTrain 跑 2 个受限 epoch（`--limit_batches=60`，丢弃第 1 个 warmup epoch，测第 2 个 epoch 含 H2D 的端到端耗时，起止均 `SynchronizeDevice`）；PyTorch 开启 `cudnn.benchmark=True`，10 warmup + 60 measured steps（数据常驻显存，严格 FP32 关闭 TF32，并另测 TF32 参考值）。显存按双方一致的纯张量峰值分配口径统计（InfiniTrain `peak_mem_mb_per_gpu` vs PyTorch `max_memory_allocated()`）。CPU 固定 `OMP_NUM_THREADS=12`，InfiniTrain 测 12 steps，PyTorch 2 warmup + 5 measured steps。

### 3.5.1 单卡 CUDA 对标

| 模型 & Batch Size | 精度 | InfiniTrain 吞吐 (sps) | Step (ms) / Epoch (s) | 峰值显存 (Alloc / Res MB) | PyTorch 同精度吞吐 / Alloc MB | 相对 PyTorch 同精度 | 相对 PyTorch FP32 |
|---|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 `bs=32` | FP32 | 4,756.6 | 6.67 / 10.51 | 348 / 480 | 7,781.7 / 312.0 | 61.1% | 61.1% |
| ResNet-18 `bs=32` | BF16 | 10,359.6 | 3.17 / 4.83 | 238 / 352 | 5,942.1 / 231.7 | 174.3% | 133.1% |
| ResNet-18 `bs=32` | FP16 | 9,404.9 | 3.33 / 5.32 | 238 / 352 | 5,507.2 / 233.7 | 170.8% | 120.9% |
| ResNet-18 `bs=64` | FP32 | 5,658.0 | 11.33 / 8.84 | 570 / 896 | 12,659.9 / 459.5 | 44.7% | 44.7% |
| ResNet-18 `bs=64` | BF16 | 12,517.0 | 5.17 / 3.99 | 349 / 512 | 11,880.7 / 305.0 | 105.4% | 98.9% |
| ResNet-18 `bs=64` | FP16 | 11,643.8 | 5.50 / 4.29 | 349 / 512 | 11,136.9 / 306.7 | 104.6% | 92.0% |
| ResNet-18 `bs=128` | FP32 | 6,195.9 | 20.67 / 8.07 | 1,013 / 1,568 | 13,477.3 / 746.7 | 46.0% | 46.0%（TF32: 39.9%） |
| ResNet-18 `bs=128` | BF16 | 13,984.5 | 9.17 / 3.58 | 572 / 864 | 21,228.5 / 448.5 | 65.9% | 103.8% |
| ResNet-18 `bs=128` | FP16 | 12,939.9 | 9.83 / 3.86 | 572 / 864 | 17,706.4 / 451.8 | 73.1% | 96.0% |
| ResNet-18 `bs=256` | FP32 | 6,122.0 | 41.83 / 8.17 | 1,898 / 3,040 | 12,816.7 / 1,341.0 | 47.8% | 47.8%（TF32: 41.4%） |
| ResNet-18 `bs=256` | BF16 | 14,308.6 | 17.83 / 3.49 | 1,016 / 1,632 | 22,675.2 / 740.3 | 63.1% | 111.6% |
| ResNet-18 `bs=256` | FP16 | 13,454.2 | 19.00 / 3.72 | 1,016 / 1,440 | 23,812.0 / 741.5 | 56.5% | 105.0% |
| MobileNetV2 `bs=128` | FP32 | 25,827.4 | 5.00 / 1.94 | 214 / 224 | 13,419.4 / 265.2 | 192.5% | 192.5%（TF32: 211.6%） |
| MobileNetV2 `bs=128` | BF16 | 23,207.4 | 5.50 / 2.15 | 122 / 160 | 10,816.8 / 172.2 | 214.6% | 172.9% |
| MobileNetV2 `bs=128` | FP16 | 20,945.5 | 6.17 / 2.39 | 122 / 160 | 9,129.1 / 171.1 | 229.4% | 156.1% |
| MobileNetV2 `bs=256` | FP32 | 41,241.8 | 6.17 / 1.21 | 409 / 448 | 25,254.0 / 463.0 | 163.3% | 163.3%（TF32: 177.6%） |
| MobileNetV2 `bs=256` | BF16 | 44,893.3 | 5.67 / 1.11 | 221 / 256 | 21,336.2 / 272.5 | 210.4% | 177.8% |
| MobileNetV2 `bs=256` | FP16 | 37,991.9 | 6.67 / 1.32 | 221 / 256 | 19,783.8 / 272.4 | 192.0% | 150.4% |

ResNet-18 因显式 `Im2Col` 需要临时 `col` 缓冲区，纯张量分配峰值比 cuDNN 隐式 GEMM 高 25%–35%，开启 BF16/FP16 后降至 572 MB（低于 PyTorch FP32 的 746.7 MB）。MobileNetV2 因 `3x3` Depthwise 核不需要 `im2col`，纯张量峰值比 PyTorch 低 19%–29%。

### 3.5.2 双卡 DDP 加速比与 PyTorch 2-GPU 对标

| 模型与配置 | 精度 | 2-GPU 吞吐 (sps) | Step (ms) / Epoch (s) | 每卡峰值显存 (Alloc / Res MB) | 相对 1-GPU 加速比 | PyTorch 2-GPU 吞吐 / Alloc MB | 相对 PyTorch 2-GPU |
|---|---|---:|---:|---:|---|---:|---:|
| ResNet-18 `bs=64` (`global=128`) | FP32 | 10,508.1 | 12.17 / 4.76 | 579 / 832 | 1.696×（强）/ 1.857×（弱） | 21,973.6 / 500.2 | 47.8% |
| ResNet-18 `bs=128` (`global=256`) | FP32 | 12,146.5 | 21.00 / 4.12 | 1,022 / 1,536 | 1.960×（弱）/ 1.984×（强） | 25,746.6 / 792.9 | 47.2% |
| ResNet-18 `bs=256` (`global=512`) | FP32 | 12,153.0 | 42.17 / 4.11 | 1,907 / 2,912 | 1.985×（弱） | - | - |
| ResNet-18 `bs=64` (`global=128`) | BF16 | 19,488.6 | 6.50 / 2.57 | 380 / 544 | 1.394×（强）/ 1.557×（弱） | 20,037.0 / 348.2 | 97.3% |
| ResNet-18 `bs=128` (`global=256`) | BF16 | 24,882.7 | 10.33 / 2.01 | 602 / 896 | 1.779×（弱）/ 1.739×（强） | 38,930.8 / 497.5 | 63.9% |
| ResNet-18 `bs=256` (`global=512`) | BF16 | 27,778.8 | 18.50 / 1.80 | 1,046 / 1,504 | 1.941×（弱） | - | - |
| ResNet-18 `bs=64` (`global=128`) | FP16 | 17,054.6 | 7.50 / 2.93 | 380 / 544 | 1.318×（强）/ 1.465×（弱） | 18,948.1 / 347.0 | 90.0% |
| ResNet-18 `bs=128` (`global=256`) | FP16 | 22,954.1 | 11.17 / 2.18 | 602 / 896 | 1.774×（弱）/ 1.706×（强） | 32,648.5 / 495.6 | 70.3% |
| ResNet-18 `bs=256` (`global=512`) | FP16 | 25,854.9 | 19.83 / 1.93 | 1,046 / 1,504 | 1.922×（弱） | - | - |
| MobileNetV2 `bs=64` (`global=128`) | FP32 | 24,717.0 | 5.17 / 2.02 | 124 / 128 | 0.957×（5 ms 延迟主导） | 10,948.5 / 172.1 | 225.8% |
| MobileNetV2 `bs=128` (`global=256`) | FP32 | 45,547.4 | 5.67 / 1.10 | 222 / 256 | 1.764×（弱） | 21,773.5 / 273.1 | 209.2% |
| MobileNetV2 `bs=256` (`global=512`) | FP32 | 74,164.6 | 6.83 / 0.67 | 418 / 448 | 1.798×（弱） | - | - |
| MobileNetV2 `bs=64` (`global=128`) | BF16 | 22,833.2 | 5.67 / 2.19 | 81 / 96 | 0.984×（5 ms 延迟主导） | 9,430.6 / 128.7 | 242.1% |
| MobileNetV2 `bs=128` (`global=256`) | BF16 | 45,631.4 | 5.67 / 1.10 | 130 / 160 | 1.966×（弱） | 17,638.7 / 178.4 | 258.7% |
| MobileNetV2 `bs=256` (`global=512`) | BF16 | 84,713.8 | 6.00 / 0.59 | 230 / 256 | 1.887×（弱） | - | - |
| MobileNetV2 `bs=128` (`global=256`) | FP16 | 35,253.6 | 7.33 / 1.42 | 130 / 160 | 1.683×（弱） | 17,394.2 / 179.0 | 202.7% |
| MobileNetV2 `bs=256` (`global=512`) | FP16 | 70,572.9 | 7.33 / 0.71 | 230 / 256 | 1.858×（弱） | - | - |

MobileNetV2 在 `per_rank_bs = 64` 时单步只有 5 ms，通信与发射延迟占主导（PyTorch 2-GPU BF16 也从 10,817 掉到 9,431 sps）；把每卡批量增到 128/256 摊薄同步开销后，弱扩展加速比回到 1.76×–1.97×。

### 3.5.3 CPU 对标与 Kernel 优化前后对比

CPU（`bs=128`, 12 线程）：ResNet-18 为 34.2 sps（PyTorch 169.7 sps，20.2%），MobileNetV2 为 707.1 sps（PyTorch 455.8 sps，155.1%）。ResNet-18 慢于 PyTorch 主要是仓库默认 CMake Release 没有开 `-march=native`，Eigen 走 SSE2 没用到 Xeon 8358P 的 AVX-512 / FMA，而 PyTorch CPU 后端用的是 oneDNN 汇编融合卷积核。

几个优化阶段的实测吞吐变化如下：

| 场景 | 初始实现 | Packed GEMM + Depthwise3x3 | 混合 BN + 共享内存 3x3 + 1D Pack | + BF16 混合精度 | 累计倍率 |
|---|---:|---:|---:|---:|---:|
| ResNet-18 1-GPU (`bs=128`) | 2,259.6 sps | 4,498.9 sps | 6,195.9 sps | 13,984.5 sps | 6.19× |
| MobileNetV2 1-GPU (`bs=128`) | ~35.2 sps | 23,864.8 sps | 25,827.4 sps | 23,207.4 sps（显存 -43%） | 733.7×（FP32） |
| MobileNetV2 1-GPU (`bs=256`) | - | 31,182.6 sps | 41,241.8 sps | 44,893.3 sps（显存 -46%） | 1.44× |
| ResNet-18 2-GPU (`global=256`) | - | 8,833.1 sps | 12,146.5 sps | 24,882.7 sps | 2.82× |
| ResNet-18 CPU (12 线程, `bs=128`) | 7.9 sps | 34.2 sps | 34.2 sps | - | 4.33× |
| MobileNetV2 CPU (12 线程, `bs=128`) | 232.5 sps | 707.1 sps | 707.1 sps | - | 3.04× |

## 3.6 算子级 Profiling 与瓶颈分析（`-DPROFILE_MODE=ON`）

在单卡 `bs=128` 稳态步（`Epoch_1_Step_15`）用仓库内置 Profiler 抓到的逐算子耗时如下（事件计时会带来少量额外开销，但各算子的相对占比反映真实瓶颈）：

### ResNet-18（1-GPU, `bs=128`）Device 耗时拆解

| 算子类别（调用次数） | FP32 Device (μs / %) | BF16 Device (μs / %) | FP16 Device (μs / %) | BF16 加速 |
|---|---:|---:|---:|---:|
| `Conv2dForward` (20) | 11,826 (27.49%) | 5,562 (28.54%) | 5,602 (28.39%) | 2.13× |
| `Conv2dBackwardInput` (19) | 11,161 (25.94%) | 5,097 (26.15%) | 5,114 (25.91%) | 2.19× |
| `Conv2dBackwardWeight` (20) | 14,435 (33.55%) | 5,046 (25.89%) | 5,051 (25.60%) | 2.86× |
| `BatchNorm2d` Fwd + Bwd (40) | 2,563 (5.96%) | 1,471 (7.55%) | 1,452 (7.35%) | 1.74× |
| `ReLU` + `Add` Fwd + Bwd (50) | 2,361 (5.48%) | 1,427 (7.32%) | 1,440 (7.30%) | 1.65× |
| `SgdAccumulateGrad` (62) | 301 (0.70%) | 317 (1.63%) | 291 (1.47%) | 0.95× |
| `Cast` (25) / `UnscaleAndCheckInf` (62) | 0 / 0 | 285 (1.46%) / 0 | 289 (1.46%) / 192 (0.97%) | - |
| Step Device 累计 | ~43.0 ms | ~19.5 ms | ~19.7 ms | 2.21× |

### MobileNetV2（1-GPU, `bs=128`）Host vs Device 耗时拆解

| 算子类别（调用次数） | FP32 Host (μs / %) | FP32 Device (μs / %) | BF16 Host (μs / %) | BF16 Device (μs / %) |
|---|---:|---:|---:|---:|
| `Conv2d` Fwd+BwdIn+BwdW (155) | 5,295 (49.47%) | 4,125 (59.46%) | 4,138 (41.38%) | 2,980 (49.20%) |
| `BatchNorm2d` Fwd+Bwd (104) | 2,507 (23.43%) | 1,599 (23.05%) | 2,282 (22.82%) | 1,579 (26.07%) |
| `SgdAccumulateGrad` (158) | 1,497 (13.99%) | 527 (7.60%) | 1,513 (15.13%) | 531 (8.77%) |
| `ReLU6` Fwd+Bwd (70) | 863 (8.06%) | 419 (6.04%) | 871 (8.71%) | 414 (6.84%) |
| `Cast` (57) | 0 | 0 | 661 (6.61%) | 298 (4.92%) |
| Step 累计 | ~10.7 ms | ~6.94 ms | ~10.0 ms | ~6.06 ms |

从两组数据可以看出，ResNet-18 主要是计算和显存带宽瓶颈：BF16 下 `Conv2d` 仍占 80.58% Device 耗时（显式 `Im2Col`/`Col2Im` 读写占较大比例），而 `Cast` 只有 1.46%、`BatchNorm2d` 只有 7.55%；FP16 比 BF16 慢约 7% 来自 62 次 `UnscaleAndCheckInf` 多出的 Host 启动开销（576 μs）。

MobileNetV2 则是另一回事：`bs=128` 下每步要发约 500 个小 kernel，Host 总时间（10.7 ms）已经超过 Device（6.94 ms），属于发射受限。这也解释了两个现象：一是 `bs=128` 时 BF16 额外的 57 次权重 `Cast` 发射（661 μs Host）抵消了 GPU 侧 1.1 ms 加速，吞吐反比 FP32 略低（23,207 vs 25,827 sps），等 batch 增到 `bs=256` 跨过发射瓶颈后 BF16 就超过 FP32（44,893 vs 41,242 sps，双卡 84,714 vs 74,165 sps）；二是最初给所有 BN 层都开了多 block 并行时，MobileNetV2 吞吐从 24,258 掉到 14,229 sps，抓了 Profile 才发现 52 个小 BN 层每层发 3 个 kernel 占了 36%+ 耗时，加上尺寸阈值切回单 block 融合后才把速度拉回来。

## 3.7 复现命令

完整环境说明、数据集目录结构和全部参数见 [`example/cifar10/README.md`](../example/cifar10/README.md)。常用复现命令如下（RTX 5090 多卡需 `libnccl.so.2 >= 2.26.2`）：

```bash
# 1. 构建 CUDA 与 CPU-only 版本并运行单测
cmake -S . -B build -G Ninja -DUSE_CUDA=ON -DUSE_NCCL=ON -DUSE_OMP=ON \
  -DBUILD_TEST=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j
OMP_NUM_THREADS=4 ctest --test-dir build -L cuda --output-on-failure

cmake -S . -B build-cpu -G Ninja -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_OMP=ON \
  -DBUILD_TEST=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j
OMP_NUM_THREADS=4 ctest --test-dir build-cpu -L cpu --output-on-failure

# 2. 单卡 / 双卡 20-Epoch 训练（支持 --model=resnet18|mobilenetv2, --dtype=fp32|bf16|fp16）
./build/cifar10 --dataset=data/cifar10/cifar-10-batches-bin --device=cuda \
  --model=resnet18 --dtype=fp32 --bs=128 --num_epoch=20 --seed=0 --save=checkpoints/resnet18

./build/infini_run --nnodes=1 --nproc_per_node=2 ./build/cifar10 \
  --dataset=data/cifar10/cifar-10-batches-bin --device=cuda \
  --model=resnet18 --dtype=bf16 --bs=64 --num_epoch=20 --seed=0 --save=checkpoints/resnet18_ddp2

# 3. PyTorch 数值对齐、双卡 DDP 验证与性能对标
python3 scripts/precision_check/cifar10_model_parity.py \
  --executable build/cifar10_precision_check --model resnet18 --device cuda \
  --batch-size 128 --height 32 --width 32 --steps 3 --output example/cifar10/weights/resnet18-cuda-b128

python3 scripts/precision_check/cifar10_ddp_verify.py \
  --build-dir build --dataset data/cifar10/cifar-10-batches-bin --output-dir build/ddp_verify

python3 scripts/precision_check/cifar10_benchmark.py \
  --cuda-exe build/cifar10 --cpu-exe build-cpu/cifar10 \
  --dataset data/cifar10/cifar-10-batches-bin --threads 12 --output build/benchmark.json
```
