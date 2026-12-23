# InfiniTrain 小型视觉模型训练支持技术报告

- 分支与 PR：`feature/cifar10-vision`（https://github.com/InfiniTensor/InfiniTrain/pull/301）
- 模型：ResNet-18（CIFAR 变体）、MobileNetV2（`width_mult = 1.0`）
- 软硬件环境：1× / 2× NVIDIA GeForce RTX 5090（`sm_120`, 32 GB, Driver 610.43.02）、Intel Xeon Platinum 8358P @ 2.60 GHz、Ubuntu Linux 5.15、CUDA 12.8、cuDNN 9.7.0、NCCL 2.26.5、PyTorch `2.6.0a0+ecf3bae40a.nv25.01`、构建要求为 CMake 3.28 以上及支持 C++20 `std::format` 的编译器

## 摘要

本项目在 InfiniTrain 中实现了卷积、分组卷积、BatchNorm 和池化等视觉算子，补充了训练与评估模式切换、SGD 动量和多卡数据分片。ResNet-18 和 MobileNetV2 均可在 CIFAR-10 上训练、评估和恢复训练。视觉算子采用 C++20 和 CUDA 实现，卷积使用 Eigen 和 cuBLAS。

在 RTX 5090 上以全局批量 128 训练 20 轮，ResNet-18 与 MobileNetV2 的单卡 FP32 测试准确率分别为 92.38% 和 77.07%。ResNet-18 单卡 FP32 吞吐为 6,256.7 张/秒，约为 PyTorch 参考值的 46.7%。保持全局批量不变，双卡吞吐为 10,517.0 张/秒，加速比为 1.68 倍。

在相同输入和初始权重下，两个模型的 16 组 CPU 与 CUDA 对照均达到赛题阈值。MobileNetV2 调整了倒残差块和分类头前的 BN 初始化，另用 4 个随机种子复验，32 组均达标。第 2.3 节保留原始初始化的误差分析。CPU 端完成了短程训练与断点验证，20 轮精度来自 GPU 实验。

---

# 一、设计文档

## 1.1 分层设计与基础库依赖

视觉部分沿用 InfiniTrain 既有的四层调用链：最上层是 `example/cifar10/` 里的模型定义、数据集和训练入口；往下是 `infini_train/include/nn/modules/vision.h` 与 `src/nn/modules/vision.cc` 提供的 `Module` 公共接口；再往下是 `infini_train/include/autograd/vision.h` 与 `src/autograd/vision.cc` 中的 `autograd::Function` 实现，负责入口连续性/dtype 校验、按需保存反向张量以及通过 `Dispatcher` 分发；最底层是 `infini_train/src/kernels/cpu/vision.cc` 和 `infini_train/src/kernels/cuda/vision.cu` 中的算子 kernel。

基础库使用情况说明如下：运行时不会 fallback 到 PyTorch 或其他深度学习框架，也没有引入 cuDNN。CUDA 端只复用了仓库已有的 `Dispatcher` 下的 `Gemm` 接口（底层 cuBLAS）和 CUDA Toolkit 自带的 `cub::BlockReduce`；CPU 端复用了仓库已引入的 `Eigen/Dense`（通过 `Eigen::Map` 做零拷贝矩阵乘）和 OpenMP。

## 1.2 视觉算子实现与反向推导

特征图统一用 `NCHW` 布局，卷积核权重用 `OIHW`（`[C_out, C_in / groups, K_H, K_W]`）布局。当前 `dilation` 固定为 `(1, 1)`，输出高宽按标准公式计算：

$$H_{\text{out}} = \left\lfloor \frac{H + 2 P_H - K_H}{S_H} \right\rfloor + 1, \quad W_{\text{out}} = \left\lfloor \frac{W + 2 P_W - K_W}{S_W} \right\rfloor + 1$$

### 1.2.1 `Conv2d`

设输入 $X \in \mathbb{R}^{N \times C \times H \times W}$、权重 $W \in \mathbb{R}^{C_{\text{out}} \times (C/G) \times K_H \times K_W}$、偏置 $b \in \mathbb{R}^{C_{\text{out}}}$、输出 $Y \in \mathbb{R}^{N \times C_{\text{out}} \times H_{\text{out}} \times W_{\text{out}}}$，令 $K = (C/G) K_H K_W$、$P = H_{\text{out}} W_{\text{out}}$。每个分组 $g \in [0, G)$ 独立展开为 $\text{col}_{n,g} \in \mathbb{R}^{K \times P}$，前向与反向关系如下：

$$Y_{n,g} = W_g \cdot \text{col}_{n,g} + b_g \mathbf{1}^T$$

$$\text{dcol}_{n,g} = W_g^T \cdot dY_{n,g}, \quad dX_{n,g} = \text{col2im}(\text{dcol}_{n,g}), \quad dW_g = \sum_{n=0}^{N-1} dY_{n,g} \cdot \text{col}_{n,g}^T, \quad db_c = \sum_{n=0}^{N-1} \sum_{p=0}^{P-1} dY_{n,c,p}$$

在 `infini_train/src/autograd/vision.cc` 中，`Conv2d::SetupContext` 会检查 `ctx_.needs_input_grad()`，仅在需要 `grad_weight` 时保存 `input`，仅在需要 `grad_input` 时保存 `weight`，这样像第一层 `conv1` 输入图像不需要梯度时就直接跳过 `Conv2dBackwardInput`。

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

CUDA 端实现时遇到了两个硬件相关问题：一是 RTX 5090 这类消费卡的 FP64 吞吐只有 FP32 的 1/64，最初在逐元素循环里直接用 `double` 累加拖慢了 BN；改为线程内循环用纯 FP32 + Welford / Chan 并行方差合并，只在 256 线程 `cub::BlockReduce` 和跨 block 合并阶段用 `double` 后，单测仍符合预期（单测在 $m=32768$ 下相对误差 $< 1.1\times 10^{-7}$）。二是不同模型的 BN 特征图尺寸差别很大：给所有层无条件开多 block 拆分统计时，ResNet-18 变快了，但 MobileNetV2 的 52 个小 BN 层因每层发 3 个 kernel 反而变慢（详见 3.6 节）。因此最终改为按尺寸自适应分派：满足 `N >= 8 && C < 256 && N * plane >= 32768` 时走多 block 并行统计 + `float4` 写回，其余走单 block 单 kernel 融合遍历。同时 BN 前反向直接接受和输出 BF16 / FP16 激活，内部参数与统计量仍维持 FP32，避免层间频繁插入 `Cast`。

### 1.2.3 其余视觉算子与框架扩展

| 组件 | 语义与反向 | 实现要点 |
|---|---|---|
| `ReLU` / `ReLU6` | $y=\max(x,0)$，$dx=\mathbb{I}(x>0)dy$；$y=\min(\max(x,0),6)$，$dx=\mathbb{I}(0<x<6)dy$ | 端点 0、6 梯度为 0；CPU 走 OpenMP，CUDA FP32 走 `float4` 向量化、16-bit 走 grid-stride |
| `MaxPool2d` | 窗口取最大并记录 flat argmax `indices_`；反向 $dx[\text{idx}_k]\mathrel{+}=dy_k$ | `indices_` 存为 `int64` 内部成员不暴露给图输出；CUDA 反向用 `fastAtomicAdd` 处理重叠窗口 |
| `AdaptiveAvgPool2d` | 动态区间 $i_0=\lfloor o_i H/O_H\rfloor$、$i_1=\lceil(o_i+1)H/O_H\rceil$ 内均值；反向累加 $dy / \lvert W_{o_i,o_j} \rvert$ | 支持任意 `output_size`；CUDA 反向采用确定性 gather（`1x1` 直接除以 `H*W`），无 `atomicAdd` |
| `Flatten` | 合并 `[start_dim, end_dim]`（默认 `1..-1`） | 委托 `Tensor::Flatten` 自动反传 |
| `Add` / `Linear` / `CrossEntropyLoss` | 复用仓库已有算子 | 为 `elementwise.cu` 和 `linear.cu` 补了 `kFLOAT16` 分发以支持 FP16 训练 |
| `SGD` | 每个参数首次收到梯度时用 `buf=g`，随后执行带 dampening 的动量更新，支持 weight decay 和 Nesterov | 动量和步数保存为 `sgd.momentum.<name>`、`sgd.t`。启用 dampening 时另存 `sgd.initialized.<name>` |
| `DataLoader` | 修复 `Stack()` 保留 `{N, d0, d1, ...}` 多维形状；增加 `mt19937_64` per-epoch `shuffle` 与 `set_seed()` | `DistributedDataLoader` 增加 `drop_last=false` 与 `BatchIndices()`，默认 `drop_last=true` 保持兼容 |

## 1.3 网络结构、各层 Shape 与初始化

两个网络定义在 `example/cifar10/net.h` 和 `net.cc` 中，共享的结构参数和 `zero_init_residual` 设置保存在 `example/cifar10/model_config.json`，C++ 代码和 Python 对标脚本共用同一份配置。所有 `state_dict` 键名与 `torchvision` 完全一致，权重可直接互载。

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

训练时卷积采用 fan-in 均匀初始化。ResNet-18 将各 BasicBlock 的 `bn2.weight` 置零。MobileNetV2 倒残差块内，ReLU6 前的 BN 缩放和偏置初值为 0.25 和 0.5，有跳连的投影层 BN 缩放为 0.01。全局池化前的 BN 两项均为 0.25。其余 BN 缩放为 1、偏置为 0。所有 BN 的运行均值和计数从 0 开始，运行方差从 1 开始。

## 1.4 BatchNorm 状态管理与 Checkpoint

在 `infini_train/include/nn/modules/module.h` 和 `src/nn/modules/module.cc` 中加入了递归 `Module::train(bool)`、`eval()`、`is_training()` 以及 `RegisterBuffer()`。`buffers_` 会跟随 `StateDict()`、`LoadStateDict()`、`BuildShardedStateDict()` 和 `To(device)`，但不进入 `Parameters()`，保证优化器不会更新或衰减 BN 统计量。同时修正了 `Sequential::Forward()` 里用 `const_cast` 原地改动调用方 `input_tensors` 的问题。

`BatchNorm2d` 在训练前向时先在主机累计批次数。读取 `num_batches_tracked`、枚举 buffers 或导出状态字典时，才把增量加到原有计数上并清零，减少逐步同步。切换浮点精度时，计数器保留 INT64 类型。

每轮保存模型参数、BN buffers、SGD 动量和步数、学习率调度器、已消费样本数及各 rank 的增强随机数状态。打乱顺序使用 `seed + epoch`，恢复时需沿用原来的批量、步数限制和训练计划。当前实现按实际批量累计样本数，FP16 另存 `grad_scaler.dat`，包含缩放因子、增长与回退参数、增长计数及跳步数。旧版缺少该文件时按启动参数重新初始化并提示。第 3.3 节的端到端续训验证覆盖双卡 FP32 和 FP16。

## 1.5 DDP 适配、非连续输入与混合精度 / Profiling

### 多卡 DDP

复用框架已有的 `DistributedDataParallel`、`ProcessGroupFactory` 和 `infini_run` 启动器，在 `example/cifar10/main.cc` 与 `precision_check.cc` 里接入了 ResNet-18 和 MobileNetV2 的多卡训练。多进程启动后，先由 rank 0 广播全部参数和 BN buffers；梯度同步只挂在 `Parameters()` 上，BN 统计量在各卡本地更新，仅在启动时广播，评估和保存采用 rank 0 的状态；反向结束后调用 `FinalizeModelGrads()` 再执行 `optimizer->Step()`。测试集评估直接调底层的 `base_model`，防止无反向阶段触发 `Reducer::PrepareForBackward()`。

为了让 CIFAR-10（50,000 样本，`global_bs = 128`）在多卡下不丢末尾 80 个样本，给 `DistributedDataLoader` 增加了 `drop_last = false` 分片模式：各 rank 按相同 `seed + epoch` 生成同一份全局排列，完整步每 rank 消费 `B` 个样本；剩余 `rem = N % (B * W)` 若 `rem >= W` 则均分为最后 1 个小 batch，否则均分并入最后 1 个完整 batch，确保所有 rank 步数一致（不卡 NCCL allreduce），同时满足 $\bigcup_r S_r = \{0,\dots,N-1\}$ 且无重叠。命令行提供 `--dump_indices` 输出每 rank 消费的索引用于核验。

另外，在 RTX 5090（`sm_120`）上实测容器自带的 `NCCL 2.25.1` 会在多卡 kernel 启动时报 `ncclMaxSharedMem 82240 exceeds maxSharedMem 79856`，将运行时 `libnccl.so.2` 升级为官方 CUDA 12 的 `NCCL 2.26.5`（`>= 2.26.2`）后恢复正常。

### 非连续输入与构建配置

非连续输入检查统一放在 `infini_train/src/autograd/vision.cc` 的 `EnsureContiguous()` 中，所有视觉算子在 `Forward`、`SetupContext`、`Backward` 入口都经过该函数；如果输入 `!IsContiguous()` 就先调用 `Contiguous()` 转为连续内存，再进后端 kernel，后端不各自重复判断。目前框架的 `Tensor` 还没有实现 stride/view（`infini_train/src/tensor.cc:500` 中 `IsContiguous()` 恒为 `true`），这一层入口为后续扩展留好了位置。

构建方面，`CMakeLists.txt` 改为允许外部通过 `-DCMAKE_CUDA_ARCHITECTURES` 指定目标架构（未指定时保留默认 `"75;80;90"`），在 RTX 5090 上指定 `120` 直接编译原生 `sm_120` SASS。

### 混合精度（BF16 / FP16 + `GradScaler`）与 Profiling

CUDA 路径在 `autocast.h` 中将 `"Conv2d"` 注册为 `CastPolicy::kLowerPrecision`，与 `"Linear"` 一致；主权重、SGD 动量、`BatchNorm2d` 参数/统计量和 `CrossEntropyLoss` 保持 FP32。因为 `BatchNorm2d` 可直接读写低精度激活，`Conv-BN-ReLU-Add` 主干全程保持 16-bit，每步只需转换卷积权重与分类头入口（ResNet-18 每步 25 次 `Cast`，MobileNetV2 57 次），显著降低激活显存。反向入口通过 `MatchDtype()` 处理混合精度边界，卷积权重和偏置反向核直接产出 FP32 梯度。

FP16 动态损失缩放封装在 `infini_train/include/grad_scaler.h` 和 `src/grad_scaler.cc`（`infini_train::GradScaler`），配套在 `accumulate_grad.cc/.cu` 中注册了 CPU / CUDA `UnscaleAndCheckInf` 核，单遍反缩放并标记 `NaN`/`Inf`。多卡模式下先完成梯度 allreduce，再对各 rank 的 `found_inf` 标志做 `AllReduce(SUM)` 并判断总和是否大于零，任一 rank 溢出时全部 rank 同步跳过更新并衰减 `scale`。Profiling 通过 `#ifdef PROFILE_MODE` 接入了仓库现有的 `Profiler::Instance()`，传 `--profile_report=<path>` 即可导出逐算子 Host/Device 耗时与峰值显存。

---

# 二、对齐性与行为分析

## 2.1 参考框架与 PyTorch 语义对应

接口参数顺序和语义主要参考 PyTorch `torch.nn` 与 `torch.optim.SGD`，网络结构与命名参考 `torchvision.models.resnet` 和 `torchvision.models.mobilenetv2`：

| 组件 | PyTorch 参考 | InfiniTrain 实现 | 对齐情况 |
|---|---|---|---|
| `Conv2d` | 标准 / 分组 / Depthwise / `1x1`，支持标量或二元组 `k/s/p` | `nn::Conv2d` 按名称对应参数，`bias` 位于 `groups` 前 | 一致（`dilation=1`） |
| `BatchNorm2d` | 训练用有偏方差归一化，以无偏方差更新 `running_var` | 使用批次统计量时每通道至少需两个值。使用已保存统计量评估时允许单值 | 一致 |
| `ReLU` / `ReLU6` | 激活与端点零梯度 | `nn::ReLU` / `nn::ReLU6` | 一致 |
| `MaxPool2d` | `stride` 默认等于 `kernel_size`，保存 argmax 反传 | `nn::MaxPool2d` 同默认规则 | 基本一致（无 `ceil_mode`） |
| `AdaptiveAvgPool2d` | 动态区间 `floor(i*H/OH)..ceil((i+1)*H/OH)` 均值 | `nn::AdaptiveAvgPool2d` 同公式 | 一致 |
| `Flatten` | 合并 `[start_dim, end_dim]` | 委托 `Tensor::Flatten` | 一致 |
| `SGD` | 首次收到梯度时直接初始化该参数的动量 | 按参数记录首次更新，兼容只保存总步数的旧断点 | 一致 |
| `Module` 状态 | 递归 `train()`/`eval()`，buffer 与 parameter 分离 | 递归切换子模块和当前模块 | 一致 |
| 混合精度 | `torch.amp.autocast` + `torch.amp.GradScaler` | `AutocastGuard` + `infini_train::GradScaler`（含 DDP 溢出同步） | 核心语义一致 |

## 2.2 未完全对齐项（MVP 边界）

1. `Conv2d` 目前固定 `dilation = 1` 且仅支持零填充，不支持非零 padding mode（`reflect`/`replicate`/`circular`）、`padding="same"` 及 1D/3D 卷积（构造时由 `CHECK_EQ(dilation, 1)` 拦截）。
2. `MaxPool2d` 不支持 `ceil_mode = true`、`dilation > 1` 和双输出返回 `indices`（由 `CHECK(!ceil_mode_)` 拦截）。
3. 未实现跨卡同步 `SyncBatchNorm`，DDP 下各卡维护本地 BN 统计量。
4. 通用非连续 stride/view 依赖框架 `Tensor` 层后续改造，当前仅在 Autograd 入口预留了 `EnsureContiguous()`。
5. MobileNetV2 分类头 `classifier[0]` 在 `torchvision` 中是 `Dropout(p=0.2)`，这里用 `Identity` 占位以保持键名一致并保证确定性数值对齐。

## 2.3 深层网络 FP32 梯度差异根因分析

早期实验将 ResNet-18 各残差分支末端的 BN 权重初始化为 1，16 组中仅 2 组全部达标。将它设为训练时的默认值 0 后，8 组 ResNet-18 均达标。此时首步的残差分支梯度路径与非零初始化不同。两套配置的结果均保存在附件中。

即使同用 PyTorch，切换 CPU 与 CUDA 后端也会改变浮点累加顺序。关闭 TF32 后，PyTorch 的 ResNet-18 在批量 128 下有 52 个 BN 输出跨过零点，梯度相对误差为 3.11e-3。下表列出早期非零残差初始化对照。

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

MobileNetV2 早期采用 `--init torchvision`，8 组中有 7 组超限。为定位 ReLU6 边界的影响，我们在 Xeon 8358P / RTX 5090 上做了以下对照。独立对比完成后，重新加载首步初始权重，在 PyTorch 反向时将 ReLU6 的导数替换为 InfiniTrain 记录的掩码，其他层照常计算。下表最后一列仅用于归因。验收采用两端独立计算的原始结果。

| 设备 / 批量 / 边长 | 掩码差异数 / 元素数 | 独立梯度 relative L2 | 统一掩码后 |
|---|---:|---:|---:|
| CPU / 1 / 64 | 3 / 498,432 | 1.201e-01 | 1.356e-02 |
| CUDA / 1 / 64 | 1 / 498,432 | 1.416e-01 | 6.316e-03 |
| CPU / 8 / 32 | 1 / 996,864 | 1.692e-02 | 8.940e-05 |
| CUDA / 8 / 32 | 2 / 996,864 | 1.678e-02 | 8.427e-05 |
| CPU / 128 / 32 | 7 / 15,949,824 | 5.814e-03 | 7.183e-06 |
| CUDA / 128 / 32 | 5 / 15,949,824 | 6.226e-03 | 5.751e-06 |
| CPU / 8 / 64 | 2 / 3,987,456 | 4.877e-03 | 1.647e-05 |
| CUDA / 8 / 64 | 0 / 3,987,456 | 1.202e-05 | 1.202e-05 |

旧初始化下，CUDA 批量 128 时有 5 个位置的反向判断不同。统一掩码后，首步梯度相对误差由 6.23e-3 降到 5.75e-6。批量 1 时仍有 6.32e-3，每通道只有 4 个值的深层 BN 可能放大了舍入误差。

新版将卷积初值与训练所用的 fan-in 分布统一。倒残差块内的 BN 将激活中心移离 ReLU6 零点，跳连分支以较小的非零缩放起步。池化前只平移一个标准差，保留小批量下的非线性。各层独立计算反向掩码。40 组实验中，52 个卷积层的首步权重梯度均有限且非全零。

## 2.4 后续可扩展方向

结合 3.6 节 Profiling 结果，后续收益最明确的几个方向是：把 `SgdAccumulateGrad` 和 `UnscaleAndCheckInf` 做成 multi-tensor 融合核，消掉 MobileNetV2 单步 158 次独立优化器 kernel 启动开销（占 Host 总时间 14%–15%）；引入 Implicit GEMM 或 Conv+BN+ReLU 融合及 CUDA Graph，降低 ResNet-18 的显式 `Im2Col`/`Col2Im` 读写和轻量网络发射延迟；补充 `SyncBatchNorm` 和 4–8 卡扩展；CPU 端开启 `-march=native`（AVX2/AVX-512）或对接 oneDNN 改善 ResNet-18 CPU 吞吐。

---

# 三、测试与性能报告

## 3.1 单元测试、基线回归与代码检查

`tests/vision/test_vision_ops.cc` 包括 19 项参数化测试和 1 项 BatchNorm 边界测试，覆盖卷积、池化、激活函数、训练与评估切换、计数器读写、混合精度和 SGD。另在 `tests/checkpoint/test_trainer_state.cc` 验证了参数在断点恢复后才首次收到梯度的情况，在 `tests/dataloader/test_dataloader.cc` 检查了多卡分片。

CPU-only 测试和静态分析在 Ubuntu 24.04 arm64 上运行。单卡 RTX 5090 复验了视觉测试、SGD 断点恢复、两个模型的数值对照和 MobileNetV2 的 FP32 训练。双卡断点、完整 CUDA 回归和性能基准沿用前期双卡实验。

| 检查项 | 执行方式 | 结果 | 备注 |
|---|---|---|---|
| 视觉测试 | `test_vision_ops_cpu`、`test_vision_ops_cuda` | CPU 17 通过、3 跳过，CUDA 构建 20/20 通过 | 跳过项依赖 CUDA |
| CPU-only `ctest` | `ctest -L cpu -j 3` | 311 通过，21 跳过，0 失败 | 共 332 项 |
| CUDA `ctest`（2× RTX 5090） | `OMP_NUM_THREADS=4 ctest -L cuda` | 26 / 26 pass | 含视觉、Transformer 与多卡上下文并行测试 |
| 基线目标编译 | CPU-only / CUDA / `PROFILE_MODE=ON` | 全部通过 | `gpt2`、`llama3`、`mnist`、`cifar10`、`cifar10_precision_check`、`infini_run` |
| 代码格式 | `clang-format-16` + `Black` | 0 违规 | 356 个 C/C++/CUDA 文件 + 12 个 Python 文件 |
| 静态分析 | `run-clang-tidy-18` + `InfiniTrainTidy.so` | 0 diagnostics | 212 条编译命令（CPU-only 数据库） |
| 头文件检查 | `iwyu_tool`（Clang 17）+ `scripts/iwyu.imp` | 0 violations | 187 个翻译单元（CPU-only 数据库） |

## 3.2 PyTorch 数值对齐结果

对比条件：PyTorch `2.6.0a0`（FP32，CUDA 下关闭 TF32，CPU 对照关闭 NNPACK），初始权重由 PyTorch 导出并由 InfiniTrain 无转换加载，相同输入和标签下用 `SGD(lr=0.01, momentum=0.9, weight_decay=5e-4)` 跑 3 步，并单独核对 `eval()` 前向输出。

### 3.2.1 共享配置下的 16 组独立对照

下表使用 `seed=0`。ResNet-18 开启 `zero_init_residual`，MobileNetV2 使用 `--init training`。Opt Step 仅统计可训练参数，BN buffers 单独比较。每组的均值、分位数、逐步 Loss 和失败原因见附件 `parity/current/`，早期将 buffers 计入 Opt Step 的对照留在 `parity/earlier/`。

| 配置 (`model-dev-bs-res`) | Eval Logits `max_abs` | Train Logits `max_abs` / `rel_l2` | Loss `max_abs` | Gradients `rel_l2` | Opt Step `max_abs` | BN Stats `max_abs` | 3-Step Loss 最大相对偏差 | 结果 |
|---|---|---|---|---|---|---|---|---|
| resnet18-cpu-b1-r32 | `2.98e-08` | 8.94e-08 / 2.53e-07 | `0.00e+00` | `2.08e-07` | `1.49e-08` | `1.19e-07` | `9.03e-08` | 达标 |
| resnet18-cuda-b1-r32 | `2.24e-08` | 1.04e-07 / 2.42e-07 | `0.00e+00` | `2.31e-07` | `2.98e-08` | `8.74e-07` | `2.71e-07` | 达标 |
| resnet18-cpu-b8-r32 | `8.20e-08` | 3.28e-07 / 5.41e-07 | `2.38e-07` | `3.90e-07` | `1.49e-08` | `1.19e-07` | `1.13e-07` | 达标 |
| resnet18-cuda-b8-r32 | `3.73e-08` | 1.64e-07 / 2.77e-07 | `0.00e+00` | `4.30e-07` | `1.19e-07` | `1.19e-07` | `1.13e-07` | 达标 |
| resnet18-cpu-b128-r32 | `8.94e-08` | 4.77e-07 / 5.24e-07 | `4.77e-07` | `4.97e-07` | `1.49e-08` | `5.96e-08` | `2.06e-07` | 达标 |
| resnet18-cuda-b128-r32 | `1.12e-07` | 3.87e-07 / 4.68e-07 | `0.00e+00` | `3.33e-07` | `1.49e-08` | `1.19e-07` | `1.04e-07` | 达标 |
| resnet18-cpu-b8-r64 | `5.96e-08` | 3.13e-07 / 5.44e-07 | `2.38e-07` | `2.55e-07` | `1.49e-08` | `5.96e-08` | `2.11e-07` | 达标 |
| resnet18-cuda-b8-r64 | `3.73e-08` | 1.19e-07 / 2.65e-07 | `0.00e+00` | `2.38e-07` | `1.49e-08` | `5.96e-08` | `0.00e+00` | 达标 |
| mobilenetv2-cpu-b1-r64 | `1.34e-07` | 2.38e-07 / 7.38e-07 | `2.38e-07` | `2.28e-05` | `1.19e-07` | `1.01e-06` | `1.12e-07` | 达标 |
| mobilenetv2-cuda-b1-r64 | `5.96e-08` | 1.79e-07 / 7.78e-07 | `2.38e-07` | `2.69e-05` | `1.19e-07` | `1.07e-06` | `1.56e-06` | 达标 |
| mobilenetv2-cpu-b8-r32 | `1.27e-07` | 1.21e-06 / 2.51e-06 | `2.38e-07` | `5.69e-06` | `5.96e-08` | `5.36e-07` | `1.68e-07` | 达标 |
| mobilenetv2-cuda-b8-r32 | `5.96e-08` | 1.61e-06 / 2.92e-06 | `2.38e-07` | `5.90e-06` | `5.96e-08` | `5.96e-07` | `1.68e-07` | 达标 |
| mobilenetv2-cpu-b128-r32 | `1.40e-07` | 1.22e-06 / 1.86e-06 | `2.38e-07` | `3.60e-06` | `5.96e-08` | `5.96e-08` | `1.03e-07` | 达标 |
| mobilenetv2-cuda-b128-r32 | `1.34e-07` | 1.88e-06 / 2.07e-06 | `0.00e+00` | `3.67e-06` | `5.96e-08` | `1.19e-07` | `0.00e+00` | 达标 |
| mobilenetv2-cpu-b8-r64 | `1.49e-07` | 3.58e-07 / 8.51e-07 | `0.00e+00` | `1.44e-06` | `2.98e-08` | `1.19e-07` | `1.10e-07` | 达标 |
| mobilenetv2-cuda-b8-r64 | `8.94e-08` | 5.33e-07 / 1.07e-06 | `0.00e+00` | `1.56e-06` | `2.98e-08` | `1.19e-07` | `1.10e-07` | 达标 |

批量 1、输入 32×32 时，MobileNetV2 深层特征图缩至 1×1，训练态 BN 每通道只有一个值。脚本对单样本默认使用 64×64。CIFAR-10 训练时，每卡每批至少需要两个样本，包括尾批。

### 3.2.2 基准配置误差分布（批量 128，32×32）

| 配置与对比项 | 元素数 | `max_abs` | `mean_abs` | `p50_abs` | `p90_abs` | `p99_abs` | `relative_l2` |
|---|---:|---|---|---|---|---|---|
| resnet18 cpu / eval_logits | 1,280 | 8.941e-08 | 1.577e-08 | 1.490e-08 | 3.353e-08 | 5.960e-08 | 3.535e-07 |
| resnet18 cpu / logits | 1,280 | 4.768e-07 | 8.572e-08 | 6.706e-08 | 1.788e-07 | 2.980e-07 | 5.241e-07 |
| resnet18 cpu / 3-step loss | 3 | 4.768e-07 | 2.384e-07 | 2.384e-07 | 4.292e-07 | 4.721e-07 | 1.336e-07 |
| resnet18 cpu / gradients | 11,173,962 | 5.262e-08 | 6.809e-12 | 0.000e+00 | 0.000e+00 | 1.455e-10 | 4.969e-07 |
| resnet18 cpu / opt_step | 11,173,962 | 1.490e-08 | 7.307e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 6.225e-10 |
| resnet18 cpu / bn_stats | 9,620 | 5.960e-08 | 2.153e-09 | 0.000e+00 | 3.725e-09 | 5.960e-08 | 1.372e-08 |
| resnet18 cuda / eval_logits | 1,280 | 1.118e-07 | 1.794e-08 | 1.490e-08 | 3.912e-08 | 5.960e-08 | 3.967e-07 |
| resnet18 cuda / logits | 1,280 | 3.874e-07 | 7.662e-08 | 5.960e-08 | 1.639e-07 | 2.682e-07 | 4.677e-07 |
| resnet18 cuda / 3-step loss | 3 | 2.384e-07 | 1.589e-07 | 2.384e-07 | 2.384e-07 | 2.384e-07 | 8.452e-08 |
| resnet18 cuda / gradients | 11,173,962 | 2.724e-08 | 5.939e-12 | 0.000e+00 | 0.000e+00 | 1.310e-10 | 3.333e-07 |
| resnet18 cuda / opt_step | 11,173,962 | 1.490e-08 | 5.632e-14 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.823e-10 |
| resnet18 cuda / bn_stats | 9,620 | 1.192e-07 | 5.971e-09 | 0.000e+00 | 1.490e-08 | 5.960e-08 | 2.246e-08 |
| mobilenetv2 cpu / eval_logits | 1,280 | 1.397e-07 | 5.160e-08 | 5.402e-08 | 9.686e-08 | 1.192e-07 | 4.150e-07 |
| mobilenetv2 cpu / logits | 1,280 | 1.222e-06 | 3.004e-07 | 2.533e-07 | 6.035e-07 | 9.835e-07 | 1.862e-06 |
| mobilenetv2 cpu / 3-step loss | 3 | 2.384e-07 | 7.947e-08 | 0.000e+00 | 1.907e-07 | 2.337e-07 | 6.035e-08 |
| mobilenetv2 cpu / gradients | 2,236,682 | 9.878e-07 | 1.221e-09 | 1.164e-10 | 3.114e-09 | 1.071e-08 | 3.598e-06 |
| mobilenetv2 cpu / opt_step | 2,236,682 | 5.960e-08 | 1.219e-11 | 0.000e+00 | 0.000e+00 | 1.164e-10 | 2.945e-09 |
| mobilenetv2 cpu / bn_stats | 34,164 | 5.960e-08 | 3.520e-09 | 0.000e+00 | 7.940e-09 | 5.960e-08 | 1.748e-08 |
| mobilenetv2 cuda / eval_logits | 1,280 | 1.341e-07 | 4.639e-08 | 4.470e-08 | 8.801e-08 | 1.129e-07 | 3.590e-07 |
| mobilenetv2 cuda / logits | 1,280 | 1.878e-06 | 3.314e-07 | 2.831e-07 | 6.855e-07 | 1.128e-06 | 2.066e-06 |
| mobilenetv2 cuda / 3-step loss | 3 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| mobilenetv2 cuda / gradients | 2,236,682 | 9.878e-07 | 1.276e-09 | 1.164e-10 | 3.260e-09 | 1.118e-08 | 3.666e-06 |
| mobilenetv2 cuda / opt_step | 2,236,682 | 5.960e-08 | 1.271e-11 | 0.000e+00 | 0.000e+00 | 1.164e-10 | 2.824e-09 |
| mobilenetv2 cuda / bn_stats | 34,164 | 1.192e-07 | 3.532e-09 | 0.000e+00 | 7.812e-09 | 5.960e-08 | 1.742e-08 |

首步 Loss 为标量，其绝对误差的均值和各分位数均等于第 3.2.1 节 的最大值。MobileNetV2 在 CUDA 批量 128 下的梯度相对误差为 3.67e-6，更新后最大参数误差为 5.96e-8。另用 `seed=1,2,3,42` 复验。合计 40 组中，CPU 和 CUDA 最大梯度相对误差分别为 2.28e-5 和 2.06e-4，均低于各自阈值 1e-4 和 1e-3。附加实验见 `parity/seeds/`，旧初始化见 `parity/torchvision/`。

在 Apple M3 上另测了 6 个种子（0、1、2、3、42、2026）。PyTorch 2.6.0 关闭 NNPACK 后，24 组 MobileNetV2 对照的最大梯度相对误差为 4.65e-5。恢复默认后端，`seed=1`、批量 128、32×32 的误差由 2.30e-6 升至 1.03223e-4，超过 CPU 阈值。该组有 1 个 ReLU6 掩码差异，统一掩码后的诊断值为 3.32e-6。记录见 `parity/mac/`。

## 3.3 Checkpoint 断点续训与双卡 DDP 校验

连续训练 4 轮，与加载 `epoch_002` 后继续两轮的结果进行比较。下表沿用前期单卡和双卡记录。双卡保存的断点也在单卡上加载评估，结果与保存时一致。

| 验证配置 | `--eval_only`（加载 `epoch_002`）vs 连续 epoch 1 | 续训 epoch 2 / 3 精度 | `model.ckpt`（含 BN） | `optimizer.ckpt` | 调度器 / RNG / `trainer_state` |
|---|---|---|---|---|---|
| `resnet18-cuda`（391 batch/ep） | `loss 1.06535 / acc 0.6227` 一致 | ep2 `0.7492`、ep3 `0.7835` 重合 | `max_abs = 0.0`（122 keys） | `max_abs = 0.0`（63 keys） | 字节级一致 |
| `mobilenetv2-cuda`（391 batch/ep） | `loss 1.94084 / acc 0.2409` 一致 | ep2 `0.3058`、ep3 `0.3156` 重合 | `max_abs = 0.0`（314 keys） | `max_abs = 0.0`（159 keys） | 字节级一致 |
| `mobilenetv2-cpu`（`limit_batches=12`） | `loss 2.59309 / acc 0.0845` 一致 | ep2 `0.1226`、ep3 `0.1372` 重合 | `max_abs = 0.0`（314 keys） | `max_abs = 0.0`（159 keys） | 字节级一致 |
| ResNet-18 双卡 FP32 | 0.973113 / 0.6598 | 0.7252、0.7871 | 0.0（122 keys） | 0.0（63 keys） | 字节级一致 |
| ResNet-18 双卡 FP16 | 1.02234 / 0.6455 | 0.7354、0.7802 | 0.0（122 keys） | 0.0（63 keys） | 字节级一致，含 GradScaler |

两模型均比较了双卡同输入与单卡梯度，以及分片输入下双卡梯度与两次单卡梯度均值。FP32、每卡批量 16 时，最大绝对误差均为 0。ResNet-18 在每卡批量 64 下还核对了首轮样本索引，每卡各 25,000 个，交集为空，并集覆盖 0 至 49,999。

## 3.4 CIFAR-10 20-Epoch 端到端训练结果

所有实验采用统一基准超参数：`global_bs = 128`（双卡每卡 64）、`epoch = 20`、`3 × 32 × 32`、标准数据增强（`RandomCrop(32, padding=4)` + `RandomHorizontalFlip(0.5)` + CIFAR-10 通道归一化）、`SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)` + 逐 iteration cosine 衰减、`seed = 0`。FP16 开启 `GradScaler(init_loss_scale=65536, growth_interval=2000)`。

```mermaid
xychart-beta
    title "CIFAR-10 20-Epoch Test Accuracy (1x RTX 5090, FP32, bs=128)"
    x-axis "Epoch" [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    y-axis "Test Accuracy (%)" 20 --> 100
    line "ResNet-18 (final 92.38%)" [45.64, 58.78, 64.58, 70.77, 75.38, 80.33, 79.88, 80.09, 83.61, 84.39, 84.49, 85.66, 85.8, 88.99, 90.59, 90.43, 91.7, 92.14, 92.43, 92.38]
    line "MobileNetV2 (final 77.07%)" [39.77, 47.88, 46.23, 52.64, 50.41, 57.06, 58.89, 60.66, 61.09, 65.48, 62.92, 64.04, 67.71, 70.93, 71.91, 74.58, 75.27, 76.21, 76.9, 77.07]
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

```mermaid
xychart-beta
    title "CIFAR-10 Cross-Entropy Loss (1x RTX 5090, FP32, bs=128)"
    x-axis "Epoch" [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    y-axis "Loss" 0 --> 3
    line "ResNet-18 train" [1.652252, 1.103542, 0.878455, 0.732762, 0.62392, 0.56272, 0.508285, 0.461097, 0.419014, 0.385756, 0.344065, 0.307838, 0.266844, 0.227478, 0.189032, 0.144681, 0.115762, 0.087687, 0.071807, 0.067089]
    line "ResNet-18 test" [1.629902, 1.173361, 1.10939, 0.838464, 0.723632, 0.587468, 0.589599, 0.591943, 0.487901, 0.460847, 0.474213, 0.430859, 0.430362, 0.323705, 0.294335, 0.297706, 0.258212, 0.248549, 0.241778, 0.241955]
    line "MobileNetV2 train" [1.758881, 1.517195, 1.423329, 1.340714, 1.253173, 1.202791, 1.144996, 1.101238, 1.062675, 1.026135, 0.978037, 0.938916, 0.902745, 0.853661, 0.811377, 0.766036, 0.727811, 0.691842, 0.6655, 0.652406]
    line "MobileNetV2 test" [1.641115, 1.449142, 1.478221, 1.294564, 1.41041, 1.189483, 1.156838, 1.118988, 1.110162, 0.977533, 1.025388, 1.004851, 0.908458, 0.827956, 0.790337, 0.729352, 0.699986, 0.672708, 0.663382, 0.659264]
```

单卡 FP32 的两项 Loss 按实际样本数加权。MobileNetV2 调整初始化后，末轮准确率从 79.69% 降至 77.07%，仍高于 70% 的要求。其余 9 组沿用前期初始化，训练 Loss 每 50 步采样一次，测试 Loss 为各批次均值的算术平均。准确率按 10,000 张测试图像计算。耗时只统计训练阶段。

| 配置（`global_bs=128`, 20 Epoch） | 精度 | Ep0 / Ep9 / Ep19 Test Acc | 末轮 Train / Test Loss | 总耗时（均值吞吐） | 每卡峰值显存 (Alloc / Res) | 备注 |
|---|---|---|---:|---:|---:|---|
| ResNet-18 1-GPU (`bs=128`) | FP32 | 45.64% / 84.39% / 92.38% | 0.0671 / 0.2420 | 165.16 s (6,055 sps) | 1,013 / 1,632 MB | 前期单卡 |
| ResNet-18 1-GPU (`bs=128`) | BF16 | 42.96% / 84.70% / 92.61% | 0.0515 / 0.2447 | 71.5 s (13,990 sps) | 572 / 992 MB | 显存 -43.5% |
| ResNet-18 1-GPU (`bs=128`) | FP16 | 46.33% / 85.46% / 92.40% | 0.0659 / 0.2476 | 77.6 s (12,885 sps) | 572 / 960 MB | `scale=524,288`，0 溢出 |
| ResNet-18 2-GPU DDP (`bs=64`) | FP32 | 49.68% / 84.73% / 92.41% | 0.0802 / 0.2420 | 124.2 s (8,050 sps) | 579 / 864 MB | 前期双卡 |
| ResNet-18 2-GPU DDP (`bs=64`) | BF16 | 46.79% / 83.89% / 92.18% | 0.0761 / 0.2491 | 51.2 s (19,512 sps) | 380 / 544 MB | 显存 -34.4% |
| ResNet-18 2-GPU DDP (`bs=64`) | FP16 | 49.52% / 82.11% / 92.27% | 0.0719 / 0.2576 | 55.0 s (18,195 sps) | 380 / 544 MB | `scale=524,288`，0 溢出 |
| MobileNetV2 1-GPU (`bs=128`) | FP32 | 39.77% / 65.48% / 77.07% | 0.6524 / 0.6593 | 41.96 s (23,832 sps) | 214 / 224 MB | 新初始化 |
| MobileNetV2 1-GPU (`bs=128`) | BF16 | 25.67% / 55.87% / 79.50% | 0.6083 / 0.5969 | 41.8 s (23,941 sps) | 122 / 160 MB | 前期单卡 |
| MobileNetV2 1-GPU (`bs=128`) | FP16 | 28.57% / 61.37% / 78.70% | 0.6508 / 0.6155 | 45.3 s (22,056 sps) | 122 / 160 MB | 早期 8 次溢出自动恢复，`scale=2,048` |
| MobileNetV2 2-GPU DDP (`bs=64`) | FP32 | 25.86% / 60.15% / 76.35% | 0.7660 / 0.6818 | 46.1 s (21,668 sps) | 124 / 128 MB | 前期双卡 |
| MobileNetV2 2-GPU DDP (`bs=64`) | BF16 | 23.16% / 53.67% / 71.05% | 0.9103 / 0.8222 | 44.2 s (22,624 sps) | 81 / 96 MB | 前期双卡 |

双卡 FP32 的 20 轮训练早于 BN 归约与部分打包内核优化。各精度的吞吐比较采用下一节同一版本的基准结果。

## 3.5 吞吐、耗时与显存对标（vs PyTorch）

InfiniTrain 运行两轮，每轮 60 步，取第二轮的训练区间（含预处理、H2D 和设备同步，每 50 步采样 Loss）。PyTorch 使用显存常驻合成输入，开启 cuDNN 算法搜索，预热 10 步后测 60 步，FP32 关闭 TF32。两端输入管线不同，比值反映各自计时范围内的吞吐。

单步耗时由批量与吞吐换算，Epoch 时间按 50,000 张图像估算。显存列为已分配 / 已保留峰值（MiB）。InfiniTrain 按测量轮的 rank 0 记录，PyTorch 从预热前开始统计，含算法搜索临时分配，双卡取两卡峰值中的较大值。

### 3.5.1 单卡 CUDA 对标

| 模型 & Batch Size | 精度 | InfiniTrain 吞吐 (sps) | Step (ms) / Epoch (s) | 峰值显存 (Alloc / Res MiB) | PyTorch 同精度吞吐 / Alloc MiB | 相对 PyTorch 同精度 | 相对 PyTorch FP32 |
|---|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 `bs=32` | FP32 | 4,815.4 | 6.64 / 10.38 | 348 / 480 | 7,732.3 / 1,428.4 | 62.3% | 62.3% |
| ResNet-18 `bs=32` | BF16 | 10,580.3 | 3.02 / 4.73 | 238 / 320 | 6,590.8 / 233.7 | 160.5% | 136.8% |
| ResNet-18 `bs=32` | FP16 | 9,760.5 | 3.28 / 5.12 | 238 / 352 | 6,130.6 / 233.7 | 159.2% | 126.2% |
| ResNet-18 `bs=64` | FP32 | 5,740.7 | 11.15 / 8.71 | 570 / 896 | 12,430.9 / 1,710.2 | 46.2% | 46.2% |
| ResNet-18 `bs=64` | BF16 | 12,747.5 | 5.02 / 3.92 | 349 / 512 | 12,943.8 / 342.3 | 98.5% | 102.5% |
| ResNet-18 `bs=64` | FP16 | 11,897.8 | 5.38 / 4.20 | 349 / 512 | 12,208.1 / 359.4 | 97.5% | 95.7% |
| ResNet-18 `bs=128` | FP32 | 6,256.7 | 20.46 / 7.99 | 1,013 / 1,568 | 13,384.4 / 2,271.0 | 46.7% | 46.7% |
| ResNet-18 `bs=128` | BF16 | 14,147.4 | 9.05 / 3.53 | 572 / 896 | 21,698.2 / 623.7 | 65.2% | 105.7% |
| ResNet-18 `bs=128` | FP16 | 13,234.0 | 9.67 / 3.78 | 572 / 864 | 18,629.5 / 695.7 | 71.0% | 98.9% |
| ResNet-18 `bs=256` | FP32 | 6,159.1 | 41.56 / 8.12 | 1,898 / 3,040 | 12,565.0 / 3,392.5 | 49.0% | 49.0% |
| ResNet-18 `bs=256` | BF16 | 14,458.2 | 17.71 / 3.46 | 1,016 / 1,472 | 23,033.2 / 1,185.5 | 62.8% | 115.1% |
| ResNet-18 `bs=256` | FP16 | 13,680.1 | 18.71 / 3.65 | 1,016 / 1,440 | 24,639.6 / 2,844.2 | 55.5% | 108.9% |
| MobileNetV2 `bs=128` | FP32 | 25,096.0 | 5.10 / 1.99 | 214 / 224 | 14,833.9 / 1,215.8 | 169.2% | 169.2% |
| MobileNetV2 `bs=128` | BF16 | 25,056.7 | 5.11 / 2.00 | 122 / 160 | 11,994.8 / 171.7 | 208.9% | 168.9% |
| MobileNetV2 `bs=128` | FP16 | 23,162.8 | 5.53 / 2.16 | 122 / 160 | 11,446.5 / 171.9 | 202.4% | 156.1% |
| MobileNetV2 `bs=256` | FP32 | 41,403.9 | 6.18 / 1.21 | 409 / 448 | 29,799.4 / 1,633.2 | 138.9% | 138.9% |
| MobileNetV2 `bs=256` | BF16 | 45,786.8 | 5.59 / 1.09 | 221 / 256 | 26,709.8 / 274.4 | 171.4% | 153.7% |
| MobileNetV2 `bs=256` | FP16 | 39,266.3 | 6.52 / 1.27 | 221 / 256 | 22,495.3 / 287.8 | 174.6% | 131.8% |

批量 128 时，ResNet-18 单卡 BF16 吞吐为 14,147.4 张/秒，约为同精度 PyTorch 的 65.2%。在 InfiniTrain 内部，使用 BF16 将分配峰值从 1,013 MiB 降至 572 MiB。

### 3.5.2 双卡 DDP 加速比与 PyTorch 2-GPU 对标

| 模型与配置 | 精度 | 2-GPU 吞吐 (sps) | Step (ms) / Epoch (s) | 每卡峰值显存 (Alloc / Res MiB) | 相对 1-GPU 加速比 | PyTorch 2-GPU 吞吐 / Alloc MiB | 相对 PyTorch 2-GPU |
|---|---|---:|---:|---:|---|---:|---:|
| ResNet-18 `bs=64` | FP32 | 10,517.0 | 12.17 / 4.75 | 579 / 832 | 1.681×（强） / 1.832×（弱） | 22,872.0 / 1,751.4 | 46.0% |
| ResNet-18 `bs=64` | BF16 | 19,468.6 | 6.58 / 2.57 | 380 / 480 | 1.376×（强） / 1.527×（弱） | 10,168.5 / 383.7 | 191.5% |
| ResNet-18 `bs=64` | FP16 | 18,159.7 | 7.05 / 2.75 | 380 / 480 | 1.372×（强） / 1.526×（弱） | 13,370.3 / 402.0 | 135.8% |
| ResNet-18 `bs=128` | FP32 | 12,175.1 | 21.03 / 4.11 | 1,022 / 1,536 | 1.977×（强） / 1.946×（弱） | 25,637.6 / 2,312.4 | 47.5% |
| ResNet-18 `bs=128` | BF16 | 24,927.1 | 10.27 / 2.01 | 602 / 896 | 1.724×（强） / 1.762×（弱） | 39,263.1 / 664.8 | 63.5% |
| ResNet-18 `bs=128` | FP16 | 23,110.0 | 11.08 / 2.16 | 602 / 896 | 1.689×（强） / 1.746×（弱） | 31,400.5 / 737.3 | 73.6% |
| ResNet-18 `bs=256` | FP32 | 12,198.7 | 41.97 / 4.10 | 1,907 / 2,912 | 1.981×（弱） | 24,704.0 / 3,432.9 | 49.4% |
| ResNet-18 `bs=256` | BF16 | 27,770.2 | 18.44 / 1.80 | 1,046 / 1,600 | 1.921×（弱） | 43,619.1 / 1,227.1 | 63.7% |
| ResNet-18 `bs=256` | FP16 | 26,005.9 | 19.69 / 1.92 | 1,046 / 1,600 | 1.901×（弱） | 44,859.3 / 2,882.4 | 58.0% |
| MobileNetV2 `bs=64` | FP32 | 21,868.4 | 5.85 / 2.29 | 124 / 128 | 0.871×（强） | 11,833.1 / 1,077.7 | 184.8% |
| MobileNetV2 `bs=64` | BF16 | 22,354.3 | 5.73 / 2.24 | 81 / 96 | 0.892×（强） | 10,124.9 / 189.0 | 220.8% |
| MobileNetV2 `bs=64` | FP16 | 19,961.7 | 6.41 / 2.50 | 81 / 96 | 0.862×（强） | 9,567.6 / 189.0 | 208.6% |
| MobileNetV2 `bs=128` | FP32 | 41,240.0 | 6.21 / 1.21 | 222 / 256 | 0.996×（强） / 1.643×（弱） | 23,374.5 / 1,223.8 | 176.4% |
| MobileNetV2 `bs=128` | BF16 | 40,314.2 | 6.35 / 1.24 | 130 / 160 | 0.880×（强） / 1.609×（弱） | 19,983.4 / 178.7 | 201.7% |
| MobileNetV2 `bs=128` | FP16 | 37,771.4 | 6.78 / 1.32 | 130 / 160 | 0.962×（强） / 1.631×（弱） | 18,989.0 / 180.4 | 198.9% |
| MobileNetV2 `bs=256` | FP32 | 73,520.7 | 6.96 / 0.68 | 418 / 448 | 1.776×（弱） | 46,580.3 / 1,641.4 | 157.8% |
| MobileNetV2 `bs=256` | BF16 | 75,404.4 | 6.79 / 0.66 | 230 / 256 | 1.647×（弱） | 39,869.4 / 282.3 | 189.1% |
| MobileNetV2 `bs=256` | FP16 | 65,967.7 | 7.76 / 0.76 | 230 / 256 | 1.680×（弱） | 37,776.9 / 296.4 | 174.6% |

`bs` 表示每卡批量。强扩展保持全局批量不变，弱扩展保持每卡批量不变。MobileNetV2 的单步计算较短，批量 64 时通信和调度开销抵消了双卡收益。ResNet-18 FP32 在全局批量 128 时达到 1.681 倍。

### 3.5.3 CPU 对标与 Kernel 优化前后对比

CPU 采用 12 线程、批量 128。InfiniTrain 测量 12 步，PyTorch 预热 2 步后测量 5 步。ResNet-18 为 31.6 张/秒（4,051 ms/步，估计 1,582 s/轮），PyTorch 为 155.4 张/秒，比值 20.3%。MobileNetV2 为 703.1 张/秒（182 ms/步，估计 71.1 s/轮），PyTorch 为 485.6 张/秒，比值 144.8%。

下表及第 3.6 节记录前期内核优化实验，分别比较同轮测试中的实现版本。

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

MobileNetV2 在批量 128 时，Host 侧累计时间为 10.7 ms，Device 侧为 6.94 ms。BF16 增加了 57 次权重转换，Host 侧累计约 661 μs。该批量下 BF16 吞吐低于 FP32。批量增至 256 后，单卡 BF16 吞吐达到 44,893 张/秒，高于 FP32 的 41,242 张/秒。对小特征图使用单 block BN 可以减少 kernel 启动次数。

## 3.7 复现命令

完整环境说明、数据集目录结构和全部参数见 [`example/cifar10/README.md`](../example/cifar10/README.md)。单卡训练和对齐实验设置 `OMP_NUM_THREADS=4`，性能基准使用 12 个线程。常用复现命令如下（RTX 5090 多卡需 `libnccl.so.2 >= 2.26.2`）：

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

export OMP_NUM_THREADS=4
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

# MobileNetV2 单样本默认 64×64。CPU 复查默认后端用 --allow-nnpack。
# --init torchvision 可复现第 2.3 节旧配置，追加 --dump-features 可记录掩码。
python3 scripts/precision_check/cifar10_ddp_verify.py \
  --build-dir build --dataset data/cifar10/cifar-10-batches-bin --output-dir build/ddp_verify
# 加 --ckpt-dtype fp16 并指定另一输出目录，复验 FP16 续训。

python3 scripts/precision_check/cifar10_benchmark.py \
  --cuda-exe build/cifar10 --cpu-exe build-cpu/cifar10 \
  --dataset data/cifar10/cifar-10-batches-bin --full-cuda --threads 12 --output build/benchmark.json
```
