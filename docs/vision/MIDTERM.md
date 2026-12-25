# InfiniTrain 小型视觉模型训练支持中期技术报告

- 大赛与赛道：2026 秋季启元人工智能大赛 · 训练系统赛道（赛题号：`T2-2-2`）
- 参赛队伍 / GitHub ID：`liuxyv`
- 开发分支：`2026-fall-liuxyv-T2-2-2`（基线提交：`bf8d208`）
- 报告日期：2026-12-25

---

## 1. 任务概述与当前进展

本赛题要求在不依赖外部深度学习框架参与运行时计算的前提下，为 `InfiniTrain` 补齐小型卷积视觉网络所需的 CPU 与 CUDA 前反向算子、自动求导节点、`nn::Module` 参数与缓冲区（Buffer）管理、断点保存与恢复，以及双卡分布式数据并行（2-GPU DDP）训练能力，并在 CIFAR-10 数据集上完成 `ResNet-18` 与 `MobileNetV2`（`width_mult = 1.0`）的端到端训练、数值对齐和性能评测。外部参考说明已按大赛规范整理于仓库根目录 [REFERENCE.md](../../REFERENCE.md)。

截至中期节点，已完成的主要工作与验证状态如下：

1. 算子与框架功能：实现了 `Conv2d`（含普通卷积、`1×1` 逐点卷积、分组卷积及 `groups = in_channels` 逐通道卷积）、`BatchNorm2d`、`ReLU`、`ReLU6`、`MaxPool2d`、`AdaptiveAvgPool2d`、`Flatten`，复用了框架既有的残差加法、`Linear` 与 `CrossEntropyLoss`；补齐了 `Module::Train()` / `Eval()` 递归切换、参数与运行统计缓冲区分离、带耦合权重衰减和动量的 `SGD`、`CosineAnnealingLR`、`FP16` / `BF16` 混合精度训练，以及不依赖 cuDNN 的自研 CUDA 卷积路径（含 `im2col + cuBLAS GEMM`、`3×3` 逐通道专用核函数与三向 Winograd $F(2\times2, 3\times3)$ 核函数）。
2. 目标硬件评测：已在模力方舟官方指定的 NVIDIA GeForce RTX 5090（`sm_120`，32 GiB，CUDA 13.1，cuDNN 9.17）单卡与物理 `2 × RTX 5090`（NCCL 2.28.9）双卡环境完成测试，并在 Tesla T4（`sm_75`）与 Intel Xeon Platinum 8358P / Core i5-12400 CPU 环境完成了跨架构回归测试。
3. 收敛、续训与双卡扩展性：在 RTX 5090 单卡 20 轮 CIFAR-10 标准增强训练下，`ResNet-18` 测试集准确率达到 `92.44%`（FP32）、`92.49%`（FP16）、`92.63%`（BF16），高于 80% 验收线；`MobileNetV2` 达到 `91.50%`（FP32）、`91.67%`（FP16）、`91.61%`（BF16），高于 70% 验收线。单卡自动调优模式下 `ResNet-18` FP32 吞吐达到同机 PyTorch 的 `100.3%–115.8%`，自研无 cuDNN 路径超过 25% 参考线。物理双卡 DDP 分片无重叠且覆盖全部 50,000 张训练样本，`AllReduce` 后梯度与单卡参考的最大绝对误差在训练态为 `0.0`、评估态不超过 `1.01e-7`（门槛 `1e-5`）；24 组双卡吞吐测试中有 23 组加速比达到 `1.50×` 以上（弱扩展 `1.41×–1.95×`，BF16 双卡峰值吞吐 `43,629.0 img/s`）。真实 50,000 张样本下单卡与双卡冷启动续训产出的检查点文件 SHA-256 与不中断连续训练逐字节一致。
4. 当前未完全通过的检查项：在严格 FP32 逐张量对齐矩阵（共 28 个场景、7,668 项检查）中，RTX 5090 CUDA 通过 `20/28` 个场景（`7,544/7,668` 项），其中 `ResNet-18` 全部 `14/14` 场景通过，剩余未通过项全部位于 `MobileNetV2` 训练态（主要为参考梯度接近零的倒残差块末端投影 BN 偏置相对 L2 超标，以及由此累积的 2 至 3 步十步损失相对偏差超 1%）；CPU 四线程矩阵通过 `7/28`（i5-12400）与 `6/28`（Xeon），主要受多线程归约顺序引起的激活零点边界导数开关差异影响。相关原因分析与后续改进计划见第 3.4 节与第 6.2 节。

---

## 2. 系统设计与框架改动

### 2.1 视觉算子与自动求导实现

所有新增视觉算子均同时提供 CPU 与 CUDA 前反向实现，并通过 `infini_train::autograd::Function` 与 `Dispatcher` 接入计算图。C++ 训练进程在运行时不调用任何外部深度学习框架；Python 脚本仅置于 `scripts/pytorch_ref/` 下用于离线生成对拍参考数据、双向转换模型权重及测量 PyTorch 基线。非连续输入张量统一在框架算子入口通过 `.Contiguous()` 转为连续 `NCHW` 布局处理，本赛题不涉及通用 `View` / `Stride` 子系统。

- `Conv2d`：支持二维 `stride`、`padding`、可选 `bias` 与 `groups`（`dilation` 固定为 1），覆盖标准卷积（`groups = 1`）、`1×1` 逐点卷积、一般分组卷积及逐通道卷积（`groups = in_channels`）。反向传播仅在 `needs_input_grad` 对应位为真时按需保存前向输入或卷积核权重。
  - CPU 后端：基于分组 `im2col` / `col2im` 与 Eigen 矩阵乘实现，并对 `3×3` 逐通道卷积提供直接空间循环路径。
  - CUDA cuDNN 后端（`--conv_backend=cudnn` / `auto`）：在 FP32 下强制使用 `CUDNN_FMA_MATH` 并过滤非 FMA 候选算法以避免 Tensor Core TF32 舍入误差；在 `FP16` / `BF16` 下启用 `CUDNN_TENSOR_OP_MATH`，按前向、反向数据、反向滤波器分别构建描述符并接入 `cudnnFindConvolution*AlgorithmEx` 自动调优器（遇到显存不足时按 `try_bytes - 1` 阶梯退让）。工作区上限按设备显存自适应选择：`<= 17 GiB` 设备采用 `clamp(totalGlobalMem / 4, 64 MiB, 1024 MiB)`，`> 17 GiB` 设备采用 `clamp(totalGlobalMem / 8, 1024 MiB, 4096 MiB)`（在 32 GiB RTX 5090 上实得 `4,018.7 MiB`）。`auto` 模式下，`3×3` 逐通道卷积默认走专用 CUDA 核函数以减少小通道分组调度开销。
  - CUDA 无 cuDNN 自研后端（`--conv_backend=custom` / `im2col`）：构建了三层非 cuDNN 实现。其一，`1×1` 紧致卷积直接调用 `cublasGemmStridedBatchedEx`，免去展开缓冲；其二，`3×3` 逐通道卷积采用专门的 CUDA 前向核、无原子加反向输入收集核以及 `cub::BlockReduce` 反向权重归约核；其三，`stride=1, pad=1, groups=1` 的标准 `3×3` 卷积独立实现了前向、反向输入 `dX` 与反向权重 `dW` 三向 Winograd $F(2\times2, 3\times3)$ 核函数（变换域统一采用 FP32 存储防止半精度溢出，工作区上限 `320 MiB`，超限自动回退至 `64 MiB` 分块 `im2col + cuBLAS GEMM`）。当编译环境未安装 cuDNN 或显式指定 `-DUSE_CUDNN=OFF` 时，系统自动使用该自研路径。
- `BatchNorm2d`：对每个通道的 $M = N \times H \times W$ 个元素，训练态前向使用当前批次均值 $\mu_B$ 与有偏方差 $\sigma_B^2$ 做归一化，并用无偏方差 $\frac{M}{M-1}\sigma_B^2$ 更新 `running_mean` 与 `running_var`；评估态前向直接读取冻结的运行统计量。反向传播在训练态完整计入均值与方差对输入的导数项 $\gamma \cdot \mathrm{invstd} \cdot [G - \mathrm{mean}(G) - z \cdot \mathrm{mean}(Gz)]$，评估态按冻结缩放因子传递梯度。CUDA 端默认启用 cuDNN 前反向（`mode=3`），实现了进程级按设备描述符缓存，并在调用 `CUDNN_BATCHNORM_SPATIAL_PERSISTENT` 前备份运行统计量，若当前形状返回 `CUDNN_STATUS_NOT_SUPPORTED` 则恢复统计量并自动回退至 `CUDNN_BATCHNORM_SPATIAL`。
- 激活、池化、展平与残差连接：`ReLU` 与 `ReLU6` 分别在 $(0, +\infty)$ 与 $(0, 6)$ 区间回传梯度，折点处导数置零；`MaxPool2d` 在填充区使用 $-\infty$ 并记录前向最大值位置索引用于反向精确散射；`AdaptiveAvgPool2d` 同时支持 `(1, 1)` 全局平均池化快速路径与按 $\lfloor i \cdot I / O \rfloor \dots \lceil (i+1) \cdot I / O \rceil$ 划分的通用尺寸池化；`Flatten` 在反向时恢复输入张量形状；残差分支相加复用框架 `Add` 节点，并在修复 `nn::Sequential::Forward` 原地改写调用方输入向量的问题后，保证主支路与捷径支路在共享分叉节点处正确累加梯度。
- 既有算子复用：分类头全连接层与损失函数直接复用框架原有的 `Linear` 与 `CrossEntropyLoss`。为兼顾混合精度与数值稳定性，补充了 `Linear` 的 `FP16` / `BF16` 前反向类型转换（在 `sm_75` 等不支持原生 `BF16` 矩阵乘的架构上自动转为 FP32 计算），并将 CPU `CrossEntropyLoss` 改为减去行最大值的 log-sum-exp 形式以避免下溢。

### 2.2 网络结构配置

赛题任务书给出了两个验收网络的组成模块要求，但未规定针对 `32×32` CIFAR-10 输入的具体卷积步长与初始化细节。工程实现中将网络拓扑参数抽离至 `example/cifar10/arch_config.json`，由 C++ 模型与 Python 对拍脚本共同读取，具体配置选型如下（逐层输出与 364 个参数/缓冲区形状核对明细见 [results/layers.md](results/layers.md)）：

- `ResNet-18`（CIFAR 配置，主验收模型）：首层 `conv1` 采用 `3×3, stride=1, padding=1, bias=False`，后接 `BatchNorm2d(64)` 与 `ReLU`，去除 ImageNet 版的首层 `7×7` 下采样与 `MaxPool2d`，防止 `32×32` 特征图过早缩小。后续 `layer1` 至 `layer4` 各含 2 个 `BasicBlock`，通道数依次为 `64, 128, 256, 512`，其中 `layer2`、`layer3`、`layer4` 首块步长为 2 并使用 `1×1 Conv2d(stride=2, bias=False) + BatchNorm2d` 投影捷径。末端经 `AdaptiveAvgPool2d((1, 1))`、`Flatten` 与 `Linear(512, 10, bias=True)` 输出分类结果。模型共有 `11,173,962` 个可训练参数及 20 组（共 40 个）BN 运行统计缓冲区。
- `MobileNetV2`（`width_mult = 1.0`，分组与逐通道卷积验收模型）：首层 `features.0` 采用 `3×3, stride=1, padding=1, bias=False` 卷积配 `BN + ReLU6`；`features.1..17` 共 7 个倒残差阶段 `(t, c, n, s)` 依次设为 `(1,16,1,1)`、` (6,24,2,1)`、` (6,32,3,2)`、` (6,64,4,2)`、` (6,96,3,1)`、` (6,160,3,2)`、` (6,320,1,1)`（将第二阶段步长由 ImageNet 的 2 调整为 1，使全局池化前特征图保持 `4×4`，避免 `batch_size = 1` 训练态下 `1×1` 空间维触发 BN 无偏方差除零）；`features.18` 为 `1×1` 卷积扩至 `1280` 通道，经全局平均池化与 `Linear(1280, 10, bias=True)` 输出（基线确定性配置未引入 `Dropout`）。当 `t = 1` 时省略 `1×1` 升维卷积；块末 `1×1` 线性投影后仅接 `BN` 不接激活函数；仅当 `stride == 1` 且输入输出通道相等时启用残差相加。模型共有 `2,236,682` 个可训练参数及 52 组（共 104 个）BN 缓冲区，同时支持 `--width_mult` 参数缩放通道宽度。

| 网络 | 阶段 / 层 | 首块步长 | 输出形状（`3×32×32` 输入，省略批维） | 输出形状（`3×64×64` 输入） |
|---|---|---:|---|---|
| ResNet-18 | `conv1 + bn1 + relu` | 1 | `64×32×32` | `64×64×64` |
| ResNet-18 | `layer1`（2 × BasicBlock） | 1 | `64×32×32` | `64×64×64` |
| ResNet-18 | `layer2`（2 × BasicBlock，首块 `1×1` 投影） | 2 | `128×16×16` | `128×32×32` |
| ResNet-18 | `layer3`（2 × BasicBlock，首块 `1×1` 投影） | 2 | `256×8×8` | `256×16×16` |
| ResNet-18 | `layer4`（2 × BasicBlock，首块 `1×1` 投影） | 2 | `512×4×4` | `512×8×8` |
| ResNet-18 | `avgpool -> flatten -> fc` | — | `512×1×1 -> 512 -> 10` | `512×1×1 -> 512 -> 10` |
| MobileNetV2 | `features.0`（Stem `3×3`） | 1 | `32×32×32` | `32×64×64` |
| MobileNetV2 | `features.1`（`t=1, c=16, n=1`） | 1 | `16×32×32` | `16×64×64` |
| MobileNetV2 | `features.2..3`（`t=6, c=24, n=2`） | 1 | `24×32×32` | `24×64×64` |
| MobileNetV2 | `features.4..6`（`t=6, c=32, n=3`） | 2 | `32×16×16` | `32×32×32` |
| MobileNetV2 | `features.7..10`（`t=6, c=64, n=4`） | 2 | `64×8×8` | `64×16×16` |
| MobileNetV2 | `features.11..13`（`t=6, c=96, n=3`） | 1 | `96×8×8` | `96×16×16` |
| MobileNetV2 | `features.14..16`（`t=6, c=160, n=3`） | 2 | `160×4×4` | `160×8×8` |
| MobileNetV2 | `features.17`（`t=6, c=320, n=1`） | 1 | `320×4×4` | `320×8×8` |
| MobileNetV2 | `features.18 -> avgpool -> classifier` | 1 | `1280×4×4 -> 1280 -> 10` | `1280×8×8 -> 1280 -> 10` |

### 2.3 状态管理、混合精度、断点续训与双卡 DDP

1. `nn::Module` 模式与缓冲区分离：在 `Module` 基类中实现了递归遍历全体子模块的 `Train(bool)` 与 `Eval()`，以及 `RegisterBuffer` / `NamedBuffers`。`Parameters()` 仅返回可训练权重供优化器更新；`Buffers()` 管理 `BatchNorm2d` 的 `running_mean` 与 `running_var`，使其不参与权重衰减与梯度更新，但随 `.To(device)` 迁移设备并随 `StateDict()` 参与检查点序列化。
2. 优化器、学习率调度与混合精度：扩展 `optimizers::SGD` 支持耦合 L2 权重衰减（$\tilde{g}_t = g_t + \lambda \theta_t$）、动量递推（$b_t = \mu b_{t-1} + \tilde{g}_t$）及动量状态序列化（当 `momentum == 0` 时返回空字典以兼容原有单元测试）；新增 `lr_schedulers::CosineAnnealingLR`，在常规 20 轮训练中按轮更新，在 10 步对齐测试中按步更新。混合精度（`--dtype=float16|bfloat16`）在 `autograd::Function` 中记录前向转换前的原始参数类型并在反向传播时自动转回 FP32 主权重类型；同时将 `BatchNorm2d` 从强制 FP32 转换列表中移除，使 `FP16` / `BF16` 激活张量直通 cuDNN 半精度批归一化接口（保留 FP32 统计量与仿射参数），配合 `--loss_scale`（`float16` 默认 `1024.0`）原地反缩放梯度，大幅减少类型转换内核开销。
3. 数据加载与断点精确恢复：原生 C++ 二进制加载器直接解析离线 CIFAR-10 数据（每条样本 1 字节标签加 3,072 字节 `CHW` 像素），先在 `[0, 1]` 原始像素空间执行 4 像素零填充 `RandomCrop(32, pad=4)` 与 `RandomHorizontalFlip(0.5)`，再按通道均值 `(0.4914, 0.4822, 0.4465)` 和标准差 `(0.2023, 0.1994, 0.2010)` 归一化，与 `torchvision.transforms` 顺序严格一致。检查点同时持久化模型参数、BN 缓冲区、`SGD` 动量缓冲区、`CosineAnnealingLR` 状态、`TrainerState`（轮次、步数、已消费样本数、并行规模 `ddp_size`）及各进程随机数发生器内部状态；加载时校验随机种子与并行规模，若 `ddp_size` 不匹配或缺失随机状态则拒绝恢复。周期保存点设在轮末学习率步进之前，从轮末恢复时补做一次调度后直接进入下一轮。
4. 双卡分布式（2-GPU DDP）：支持通过 `infini_run --nproc_per_node=2` 多进程或单进程双线程启动。训练开始前由 Rank 0 广播初始参数与缓冲区；每轮由相同随机种子生成长度 50,000 的全局排列 $\pi_e$，Rank $r$ 读取满足 $i \bmod W == r$ 的不交叠子集（双卡各 25,000 张，每轮 195 个整批加 1 个 40 张尾批），并支持跨卡归约位掩码校验 `并集 = 50,000` 且 `交集 = 0`。修复了框架 `infini_train/src/kernels/cpu/slice.cc` 原先将指针硬编码为 `float*`（4 字节）导致切片 `kINT64`（8 字节）分类标签时越界截断的问题，改为基于 `kDataTypeToSize` 的通用字节拷贝。反向梯度经 `DistributedDataParallel` 分桶与 NCCL `AllReduce` 求均值同步。

---

## 3. 对齐性分析与数值验证

### 3.1 与 PyTorch 的接口语义对照与实现边界

| 模块 / 接口 | 已对齐的 PyTorch 语义 | 当前实现边界与工程策略说明 |
|---|---|---|
| `Conv2d` | 标准卷积、`1×1` 逐点、分组卷积与逐通道卷积（`groups = in_channels`）、二维步长/填充、可选偏置及前反向梯度 | `dilation` 固定为 1，采用 `NCHW` 连续内存布局；非连续输入在入口物化。`auto` 模式下 `3×3` 逐通道卷积调用自研 CUDA 核。 |
| `BatchNorm2d` | 训练态采用批均值与有偏方差归一化、无偏方差更新运行统计；评估态冻结运行统计并按固定缩放系数回传输入梯度 | 常规训练默认启用 `CUDNN_BATCHNORM_SPATIAL_PERSISTENT`；当设置 `INFINITRAIN_DETERMINISTIC=1` 时自动切换为确定性 `CUDNN_BATCHNORM_SPATIAL`。InfiniTrain 固定 `momentum`，不包含 `num_batches_tracked` 字段（权重转换脚本通过 `--batches` 重建）。 |
| `ReLU` / `ReLU6` | 正区间与 `(0, 6)` 区间梯度透传，折点 `0` 与 `6` 处导数为 0 | 正式评测使用原始激活值直接计算导数；离线掩码替换仅用于误差来源诊断。 |
| `MaxPool2d` / `AdaptiveAvgPool2d` | 最大池化负值支持、填充区不参与竞争、相同最大值取首索引；自适应平均池化支持 `(1, 1)` 与非整除通用窗口划分 | 最大池化保存 `int64` 展平索引并在反向按感受野收集；自适应平均池化按重叠区间分摊累加梯度。 |
| `Flatten` / 残差 `Add` / `Linear` / `CrossEntropyLoss` | 展平与反向形状还原、残差双分支梯度汇聚、均值交叉熵 log-sum-exp 数值稳定计算 | 复用框架既有 `Linear` 与 `CrossEntropyLoss`，补齐 `Linear` 半精度前反向与 CPU 交叉熵防下溢处理。 |
| `SGD` / `CosineAnnealingLR` | 耦合权重衰减先加梯度再更新动量缓冲；余弦退火公式 $\eta_t = \eta_{\min} + \frac{1}{2}(\eta_0 - \eta_{\min})(1 + \cos(\pi t / T_{\max}))$ | 20 轮正式训练按轮步进（$T_{\max} = 20$），10 步轨迹对齐测试按步步进，由配置显式区分。 |

为兼顾日常训练速度与位级对拍可复现性，`example/cifar10/main.cc` 仅在验证模式（`align`、`verify_ckpt`、`ddp_verify_grad`）且未显式设置环境变量时默认注入 `INFINITRAIN_DETERMINISTIC=1`（同时在 `ddp_verify_grad` 中默认固定直连 GEMM 算法编号 `1`，避免 cuDNN 9.17 在单卡 `N=8` 与双卡每进程 `N=4` 间切换 Winograd 与隐式 GEMM 算法），而 `train`、`eval`、`benchmark` 模式默认开启非确定性快速路径。卷积模块未来也可作为 ViT 的 Patch Embedding（`kernel_size = stride = patch_size`）复用，但本阶段未实现序列位置编码与视觉注意力训练。

### 3.2 单算子与默认单步数值对齐结果

所有数值对齐测试均在 FP32 下关闭 TF32（`NVIDIA_TF32_OVERRIDE=0`），使用固定随机种子 `2026`，相对 L2 误差按赛题公式 $\|a - b\|_2 / (\|b\|_2 + 10^{-12})$ 计算。

单算子层面，19 组测试用例共包含 60 项前反向与运行统计检查（覆盖不同步长、填充、偏置开关的标准/分组/逐点/逐通道卷积，训练与评估态 `BatchNorm2d`，`ReLU`、`ReLU6`、`MaxPool2d`、全局与通用 `AdaptiveAvgPool2d`、`Flatten` 及残差加法）。在 RTX 5090 四种卷积后端（[auto](results/rtx5090_ops_auto.md)、[cudnn](results/rtx5090_ops_cudnn.md)、[custom](results/rtx5090_ops_custom.md)、[im2col](results/rtx5090_ops_im2col.md)）、Tesla T4 三种后端（[cudnn](results/t4_ops_cudnn.md)、[custom](results/t4_ops_custom.md)、[im2col](results/t4_ops_im2col.md)）以及两套 CPU 环境（[Xeon](results/cpu_xeon_ops.md)、[i5-12400](results/cpu_ops.md)）上，全部 `60 / 60` 项检查均通过，RTX 5090 与 Xeon 上最大绝对误差不超过 `1.431e-5`，最大相对 L2 不超过 `3.265e-7`。

整模型默认单步测试（`step1`：批量 8，输入 `3×32×32`，训练态，执行前向、交叉熵、反向传播与一步 `SGD` 更新）需在 CPU 与 CUDA 上同时对照。下表给出官方 RTX 5090（`cudnn` 确定性路径，同机绑定与 PyTorch 一致的 cuDNN 9.17 动态库）与四线程 CPU（i5-12400）的逐类别最差张量实测统计量（含最大绝对误差、均值绝对误差、P50/P95/P99 分位数及相对 L2）：

| 设备与模型 | 检查类别（通过 / 总数） | 对应门槛 | 最差张量 | `max_abs` | `mean_abs` | `p50` | `p95` | `p99` | `rel_L2` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| RTX 5090 · ResNet-18 | Forward Logits（1/1） | `max<=1e-3, rel<=1e-4` | `logits` | `2.384e-07` | `5.011e-08` | `4.470e-08` | `1.192e-07` | `1.796e-07` | `1.285e-07` |
| RTX 5090 · ResNet-18 | CrossEntropyLoss（1/1） | `max<=1e-5` | `loss` | `2.384e-07` | `2.384e-07` | `2.384e-07` | `2.384e-07` | `2.384e-07` | `9.617e-08` |
| RTX 5090 · ResNet-18 | BN Running Stats（40/40） | `max<=1e-5` | `bn1.running_mean` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| RTX 5090 · ResNet-18 | 参数梯度（62/62） | `rel<=1e-3` | `layer1.0.bn2.bias` | `2.552e-07` | `1.089e-07` | `1.029e-07` | `2.459e-07` | `2.517e-07` | `8.371e-06` |
| RTX 5090 · ResNet-18 | 更新后参数（62/62） | `max<=1e-5` | `conv1.weight` | `5.141e-07` | `8.523e-08` | `7.078e-08` | `2.112e-07` | `2.943e-07` | `1.800e-06` |
| RTX 5090 · MobileNetV2 | Forward Logits（1/1） | `max<=1e-3, rel<=1e-4` | `logits` | `4.470e-08` | `1.298e-08` | `1.490e-08` | `3.017e-08` | `4.470e-08` | `1.443e-07` |
| RTX 5090 · MobileNetV2 | CrossEntropyLoss（1/1） | `max<=1e-5` | `loss` | `2.384e-07` | `2.384e-07` | `2.384e-07` | `2.384e-07` | `2.384e-07` | `1.057e-07` |
| RTX 5090 · MobileNetV2 | BN Running Stats（104/104） | `max<=1e-5` | `features.0.1.running_mean` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| RTX 5090 · MobileNetV2 | 参数梯度（141/158，未全过） | `rel<=1e-3` | `features.7.conv.3.bias` | `2.421e-08` | `7.449e-09` | `6.985e-09` | `1.662e-08` | `2.011e-08` | `1.003e+00` |
| RTX 5090 · MobileNetV2 | 更新后参数（158/158） | `max<=1e-5` | `features.1.conv.0.0.weight` | `5.662e-07` | `9.913e-08` | `8.196e-08` | `2.433e-07` | `4.629e-07` | `9.905e-07` |
| CPU · ResNet-18 | Forward Logits（1/1） | `max<=1e-4` | `logits` | `2.617e-06` | `6.064e-07` | `5.141e-07` | `1.313e-06` | `1.762e-06` | `1.453e-06` |
| CPU · ResNet-18 | CrossEntropyLoss（1/1） | `max<=1e-5` | `loss` | `7.153e-07` | `7.153e-07` | `7.153e-07` | `7.153e-07` | `7.153e-07` | `2.885e-07` |
| CPU · ResNet-18 | BN Running Stats（40/40） | `max<=1e-5` | `layer4.1.bn1.running_var` | `3.576e-07` | `8.463e-08` | `1.192e-07` | `2.384e-07` | `3.511e-07` | `1.150e-07` |
| CPU · ResNet-18 | 参数梯度（45/62，未全过） | `rel<=1e-4` | `layer2.0.bn1.bias` | `2.451e-04` | `1.928e-06` | `1.118e-08` | `3.304e-08` | `4.625e-08` | `2.337e-03` |
| CPU · ResNet-18 | 更新后参数（54/62，未全过） | `max<=1e-5` | `layer2.0.conv1.weight` | `1.033e-04` | `1.482e-07` | `1.863e-09` | `7.451e-09` | `1.118e-08` | `4.963e-05` |
| CPU · MobileNetV2 | Forward Logits（1/1） | `max<=1e-4` | `logits` | `3.710e-06` | `1.068e-06` | `9.257e-07` | `2.564e-06` | `3.487e-06` | `1.114e-05` |
| CPU · MobileNetV2 | CrossEntropyLoss（1/1） | `max<=1e-5` | `loss` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| CPU · MobileNetV2 | BN Running Stats（104/104） | `max<=1e-5` | `features.16.conv.3.running_var` | `3.815e-06` | `1.013e-06` | `8.345e-07` | `2.629e-06` | `3.219e-06` | `9.389e-07` |
| CPU · MobileNetV2 | 参数梯度（3/158，未全过） | `rel<=1e-4` | `features.13.conv.3.bias` | `3.968e-09` | `1.122e-09` | `1.008e-09` | `2.798e-09` | `3.690e-09` | `1.981e+00` |
| CPU · MobileNetV2 | 更新后参数（60/158，未全过） | `max<=1e-5` | `features.1.conv.0.0.weight` | `4.758e-03` | `1.021e-03` | `8.798e-04` | `2.549e-03` | `3.411e-03` | `9.917e-03` |

注：表中梯度行按赛题判据选取 `rel_L2` 最大的张量（在 RTX 5090 上，`ResNet-18` 全部 62 个梯度的全局最大绝对误差为 `grad.conv1.weight` 的 `5.156e-06`，`MobileNetV2` 全部 158 个梯度的全局最大绝对误差为 `grad.features.1.conv.0.0.weight` 的 `5.722e-06`）。Xeon CPU 默认单步的前向、损失与运行统计同样全部达标，但反向梯度与更新后参数表现与 i5-12400 类似，详见 [results/cpu_xeon_matrix.md](results/cpu_xeon_matrix.md)。

### 3.3 多场景覆盖矩阵与十步损失轨迹

按照赛题覆盖矩阵要求，对每个模型测试 14 个场景（默认单步 `step1`、十步连续更新 `steps10`，以及批量 `1 / 8 / 128` × 分辨率 `32×32 / 64×64` × 模式 `train / eval` 共 12 个组合，其中 `eval` 场景加载 PyTorch 训练 10 步后的非平凡参数与运行统计）。双模型合计 28 个场景、7,668 项逐张量与轨迹检查。使用 `scripts/vision_match_cudnn.sh` 时，子进程通过 `LD_LIBRARY_PATH` 绑定与当前 PyTorch 完全相同的 `libcudnn.so` 动态库文件并开启确定性开关，不加载 PyTorch 运行时。各环境的矩阵通过情况汇总如下：

| 环境与配置 | ResNet-18 通过场景 | MobileNetV2 通过场景 | 总通过场景 | 通过检查项 / 7,668 | ResNet-18 十步最大相对损失差 | MobileNetV2 十步最大相对损失差 |
|---|---:|---:|---:|---:|---:|---:|
| [RTX 5090 `cudnn` 确定性](results/rtx5090_cudnn_matrix.md) | `14 / 14`（2,170） | `6 / 14`（5,374） | `20 / 28` | `7,544`（98.38%） | `0.514%`（12/12 通过） | `4.400%`（第 6、10 步超 1%） |
| [RTX 5090 `auto` 确定性](results/rtx5090_auto_matrix.md) | `14 / 14`（2,170） | `6 / 14`（5,373） | `20 / 28` | `7,543`（98.37%） | `0.514%`（12/12 通过） | `2.192%`（3 步超 1%） |
| [Tesla T4 `cudnn` 确定性](results/t4_default1024_matrix.md) | `14 / 14`（2,170） | `6 / 14`（5,372） | `20 / 28` | `7,542`（98.36%） | `0.855%`（12/12 通过） | `3.991%`（4 步超 1%） |
| [CPU i5-12400（4 线程通用构建）](results/cpu_matrix.md) | `4 / 14`（1,535） | `3 / 14`（4,086） | `7 / 28` | `5,621`（73.30%） | `0.765%`（12/12 通过） | `4.699%`（第 6、9、10 步超 1%） |
| [CPU Xeon 8358P（4 线程）](results/cpu_xeon_matrix.md) | `3 / 14`（1,586） | `3 / 14`（3,877） | `6 / 28` | `5,463`（71.24%） | `0.929%`（12/12 通过） | `5.847%`（4 步超 1%） |

可以看到：

1. 在 RTX 5090（`cudnn` 与 `auto`）和 Tesla T4 上，`ResNet-18` 的全部 14 个场景（2,170 项检查）全部通过，RTX 5090 上最差单张量相对 L2 为 `2.748e-5`（`matrix_bs128_res64_train`），十步连续训练每步相对损失差峰值仅为 `0.514%`（远低于 `1%` 门槛）；`MobileNetV2` 的全部 6 个 `eval` 评估态场景（2,532 项检查）也全部通过。
2. 若在 T4 上强制关闭确定性开关、始终使用 `CUDNN_BATCHNORM_SPATIAL_PERSISTENT`（对照实验 `t4_w2_persistent`），`ResNet-18` 在 `bs = 1` 的 4 个场景仍全部通过，但在 `bs >= 8` 的 6 个训练态场景因多线程块原子归约波动出现细微偏差（总通过降至 `14/28`）；开启 `INFINITRAIN_DETERMINISTIC=1` 自动切换回 `SPATIAL` 后，解压后的 CSV 明细与 `t4_default1024` 逐字节一致（`20/28`）。
3. `ResNet-18` 在所有 GPU 与 CPU 环境下的十步训练损失轨迹（[cpu_resnet18_steps10.md](results/cpu_resnet18_steps10.md) 等）均保持在 `1%` 相对偏差以内且单调下降趋势一致，学习率序列最大绝对误差均为 `3.725e-9`。

### 3.4 未达标项拆解与原因分析

按赛题要求保留全部原始失败记录，不做阈值放宽或结果置零。针对当前两类未通过项，通过独立离线诊断定位了具体成因：

1. CUDA 下 `MobileNetV2` 训练态的 122 项梯度超标与多步偏差（详见 [rtx5090_cudnn_matrix.md](results/rtx5090_cudnn_matrix.md) 与 [bn_bias.json](results/bn_bias.json)）：
   在 RTX 5090 `cudnn` 矩阵剩余的 124 个失败项中，有 119 项集中出现在 `MobileNetV2` 全部 17 个倒残差块末端线性投影后的 `BatchNorm2d` 偏置梯度（`grad.features.1.conv.2.bias` 及 `grad.features.2..17.conv.3.bias`，在 7 个训练态场景中各出现 1 次），其最大绝对误差仅为 `2.095e-09` 至 `3.502e-07`。数学上，倒残差块末端 BN 的偏置在每个通道上叠加一个空间与批次维恒定的常数，紧接的下一块首层 `1×1` 卷积将其线性映射为新的通道常数，随后训练态 BN 在减去当前批次均值时会将该常数完全抵消。在 CPU 上将初始权重转为 FP64 实测（[bn_bias.json](results/bn_bias.json)），这 17 个偏置在训练态的真实梯度幅值仅为 `6.106e-16`（给所有 17 个偏置同时加上 `0.125` 后，FP64 训练态输出 logits 最大变化仅 `5.954e-15`，而在冻结统计的评估态下变化达 `2.921e-2`）。由于 FP32 下参考梯度范数本身只有 $10^{-8}\sim 10^{-7}$（远大于分母保护项 $10^{-12}$），不同内核归约顺序产生的 $10^{-8}$ 级舍入差异即可使相对 L2 接近 `1.0`。其余 5 项失败为大批量/大分辨率下首层 `grad.features.0.1.weight` 的 3 项轻微超标（`max_abs = 2.798e-7`, `rel_L2 = 2.113e-3`，门槛 `1e-3`，与 PyTorch 内部调用 `aten::_conv_depthwise2d` 及持久化 BN 归约路径差异有关）以及多步累积后第 6、10 步损失相对偏差达 `1.19%` 与 `4.40%`。
2. CPU 多线程与后端归约顺序对激活折点导数开关的放大效应（详见 [cpu_activation_gates.json](results/cpu_activation_gates.json) 与 [cpu_reference_stats.json.gz](results/cpu_reference_stats.json.gz)）：
   在 CPU 默认单步中，`ResNet-18` 共 `4,456,448` 个激活元素里仅有 `layer2.0.relu1` 的 1 个零点附近元素（输入差 `6.855e-7`）与 PyTorch 四线程 oneDNN 参考的导数符号不同，`MobileNetV2` 共 `12,017,664` 个元素中有 12 个位置不同。仅在离线 PyTorch 诊断副本中固定这几处导数掩码（前向输出不变），全部参数拼接梯度的相对 L2 在 `ResNet-18` 上即从 `8.806e-4` 降至 `2.820e-6`，在 `MobileNetV2` 上从 `1.266e-2` 降至 `7.976e-6`。即使完全不运行 InfiniTrain，仅将 PyTorch 自身从“4 线程 + oneDNN 开启”切换为“1 线程”或“关闭 oneDNN”，PyTorch 自身也有 `56/62`（ResNet-18）与 `155/158`（MobileNetV2）个梯度相对原四线程参考超出 `1e-4`（见 [cpu_reference_stats.json.gz](results/cpu_reference_stats.json.gz)）。这表明在未做逐层双精度累加的 CPU 实现中，卷积前向微小的浮点归约次序差异跨过 `ReLU` / `ReLU6` 折点后，会在深层反向传播中被显著放大。

---

## 4. 训练收敛、权重互通与双卡分布式验证

### 4.1 CIFAR-10 20 轮收敛与数据增强消融

标准训练配置采用 50,000 张训练图像与 10,000 张测试图像（数据源哈希记录于 `scripts/pytorch_ref/cifar10_sources.txt`），`batch_size = 128`（每轮 391 步，总计 7,820 步），`epochs = 20`，随机种子 `2026`，`SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)` 配合按轮步进的 `CosineAnnealingLR(T_max=20, eta_min=0)`。准确率取第 20 轮结束时在完整测试集上的评估值，不挑选中间最佳轮次。

在官方 RTX 5090 单卡上完成了 `FP32`、`FP16`（`loss_scale=1024`）、原生 Blackwell `BF16` 以及关闭数据增强（`--no_augment`）共 8 组完整 20 轮训练，并与同机 PyTorch FP32 基线对比（原始逐轮记录见 [rtx5090_training_20ep.json](results/rtx5090_training_20ep.json)）：

| 运行配置（RTX 5090 单卡，seed 2026） | 验收门槛 | 第 20 轮测试准确率 | 末轮训练损失 | 末轮测试损失 | 训练循环累计耗时 | 平均训练吞吐（img/s） | 显存池峰值（MB） |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 · FP32 · 标准增强 | `>= 80.0%` | `92.44%` | `0.071464` | `0.240466` | `121.89 s` | `8,204.1` | `2,656` |
| ResNet-18 · FP32 · 无数据增强 | `>= 75.0%` | `86.62%` | `0.001768` | `0.464573` | `119.80 s` | `8,347.2` | `2,656` |
| ResNet-18 · FP16 · 标准增强 | `>= 80.0%` | `92.49%` | `0.067264` | `0.232443` | `69.20 s` | `14,450.9` | `2,720` |
| ResNet-18 · BF16 · 标准增强 | `>= 80.0%` | `92.63%` | `0.068457` | `0.236346` | `69.30 s` | `14,430.0` | `2,592` |
| MobileNetV2 · FP32 · 标准增强 | `>= 70.0%` | `91.50%` | `0.133562` | `0.255583` | `256.36 s` | `3,900.8` | `3,648` |
| MobileNetV2 · FP32 · 无数据增强 | `>= 65.0%` | `89.45%` | `0.004570` | `0.394649` | `252.13 s` | `3,966.2` | `3,648` |
| MobileNetV2 · FP16 · 标准增强 | `>= 70.0%` | `91.67%` | `0.132573` | `0.249190` | `155.56 s` | `6,428.4` | `2,464` |
| MobileNetV2 · BF16 · 标准增强 | `>= 70.0%` | `91.61%` | `0.133746` | `0.248279` | `156.90 s` | `6,373.5` | `1,920` |
| 同机 PyTorch · ResNet-18 FP32 增强 | — | `92.00%` | — | — | `107.73 s` | `9,282.5` | — |
| 同机 PyTorch · MobileNetV2 FP32 增强 | — | `91.35%` | — | — | `130.08 s` | `7,687.6` | — |

所有配置的收敛精度均明显超过赛题门线，且与同机 PyTorch FP32 收敛水平（`92.00%` / `91.35%`）相当；开启数据增强分别为 `ResNet-18` 和 `MobileNetV2` 带来 `+5.82` 与 `+2.05` 个百分点的泛化提升。启用 `FP16` / `BF16` 混合精度后，单卡 20 轮训练耗时在 `ResNet-18` 上缩短约 `43%`（由 `121.9 s` 降至 `69.2 s`），在 `MobileNetV2` 上缩短约 `39%`（由 `256.4 s` 降至 `155.6 s`），且测试准确率无退化。此外，在 Tesla T4（`sm_75`）上同样完成了 20 轮收敛验证：`ResNet-18` 为 `92.19%`（FP32，[training.json](results/training.json)）与 `92.41%`（FP16，`466.98 s`），`MobileNetV2` 为 `91.58%`（FP32）与 `91.89%`（FP16，`569.33 s`）；在四线程 i5-12400 CPU 上实测了 `ResNet-18` 真实 CIFAR-10 单轮完整训练（[cpu_epoch.json](results/cpu_epoch.json)，耗时 `1,340.32 s`，首轮测试准确率 `41.76%`）。

### 4.2 PyTorch 权重双向转换与断点续训验证

1. 跨框架权重双向互通（`scripts/pytorch_ref/convert_weights.py`）：实现了 InfiniTrain 原生 `model.ckpt`（小端 CKPT v1）与 PyTorch `state_dict` 之间的双向无损转换工具。对 T4 FP32（[weight_exchange.json](results/weight_exchange.json)）、RTX 5090 单卡 6 组增强训练快照（[rtx5090_training_20ep.json](results/rtx5090_training_20ep.json)）以及双卡 DDP 6 组训练快照（[rtx5090_ddp_training_20ep.json](results/rtx5090_ddp_training_20ep.json)）逐一执行“导出至 PyTorch -> 在 PyTorch 上评测全部 10,000 张测试图像 -> 导回 InfiniTrain 复测”：全部 `102/102`（ResNet-18）与 `262/262`（MobileNetV2）个 FP32 参数和 BN 统计张量往返逐值相等，InfiniTrain 原始权重、导回权重与 PyTorch 三者在 10,000 张测试集上的分类准确率差值均为 `0.0`，平均交叉熵损失差值在 `6.33e-10` 至 `3.98e-8` 之间。
2. 断点冷启动严格恢复：
   - 合成数据与子集状态回归：在 CPU 与 CUDA（T4、RTX 5090 单卡及双卡）上，合成输入“连续 4 步”与“第 2 步保存冷重启续训 2 步”输出的所有参数和 BN 缓冲区差值均为 `0.0`。使用 15 张训练图（批量 4、含不可整除尾批 3）在按轮和按步两种学习率调度下测试第 2、4、8 步冷启动恢复，后续每步损失、学习率及最终检查点文件 SHA-256 全部一致，已结束的第 8 步不重复执行；同时 5 类异常输入与错误 `ddp_size` 反例均按预期拒绝加载（[cpu_resume.json](results/cpu_resume.json)）。
   - 完整 50,000 张 CIFAR-10 真实训练冷恢复：在 RTX 5090 单卡上从第 1 轮末 `step_000391` 冷重启恢复训练至第 2 轮末 `step_000782`，产出的全部 6 个检查点文件（`metadata.json`、`trainer_state.json`、`lr_scheduler.ckpt`、`rng_state_rank_000000.ckpt`、`model.ckpt`、`optimizer.ckpt`）与不中断连续训练 2 轮产出的文件 SHA-256 逐字节相同；在物理 `2 × RTX 5090` 双卡 DDP 下从 `step_000196` 冷恢复至 `step_000392`，全部 7 个文件（含双进程各自的 `rng_state_rank_00000{0,1}.ckpt`）SHA-256 同样逐字节完全一致。

### 4.3 `2 × RTX 5090` 双卡 DDP 一致性与 20 轮分布式训练

在物理 `2 × NVIDIA GeForce RTX 5090`（PCIe `NODE` 互联，NCCL `2.28.9`）上执行 `scripts/pytorch_ref/check_ddp.py` 与多模式分布式校验（完整结果见 [rtx5090_ddp_verification_and_scaling.json](results/rtx5090_ddp_verification_and_scaling.json)）：

| 校验项目 | 数据分片 / 状态 | ResNet-18 梯度最大绝对误差 | MobileNetV2 梯度最大绝对误差 | 断点恢复结果 |
|---|---|---|---|---|
| 双进程 `check_ddp.py` 评估态（`N=8` 对照 `2×4`） | 并集 `50,000` / 交集 `0` | `1.006e-07`（62/62 通过） | `9.313e-10`（158/158 通过） | 7 文件 SHA-256 一致 |
| 双进程 `check_ddp.py` 训练态（局部 BN 微批均值对照） | `all_passed = true` | `0.0`（63/63 含平均损失） | `0.0`（159/159 含平均损失） | 7 文件 SHA-256 一致 |
| 单进程双线程 `--nthread_per_process=2` | `PASS` | 评估 `1.006e-07` / 训练 `0.0` | 评估 `9.313e-10` / 训练 `0.0` | — |
| 黄金权重初始化 DDP vs 单卡参考 | `PASS` | `0.0`（63/63） | `0.0`（159/159） | 按步调度 7 文件一致 |

双卡 `AllReduce` 后的参数梯度与等价单卡梯度最大误差不超过 `1.006e-7`，远低于赛题规定的 `1e-5` 上限。进一步在 `2 × RTX 5090` 上完成了 6 组完整 20 轮 CIFAR-10 双卡 DDP 训练（[rtx5090_ddp_training_20ep.json](results/rtx5090_ddp_training_20ep.json)，当每卡批量设为 128、全局批量翻倍至 256 时按线性缩放规则取初始学习率 `0.2`，总步数 `3,920`）：

| 双卡 20 轮配置（`2 × RTX 5090`） | 学习率 / 总步数 | 第 20 轮测试准确率 | 末轮测试损失 | 训练循环累计耗时 | 平均全局吞吐（img/s） | 相对同机单卡训练加速 |
|---|---|---:|---:|---:|---:|---:|
| ResNet-18 · FP32 · 每卡 64（全局 128） | `0.1 / 7,820` | `91.79%` | `0.250357` | `93.59 s` | `10,684.9` | `1.36×` |
| ResNet-18 · FP32 · 每卡 128（全局 256） | `0.2 / 3,920` | `90.25%` | `0.293906` | `79.29 s` | `12,611.9` | `1.60×` |
| ResNet-18 · BF16 · 每卡 128（全局 256） | `0.2 / 3,920` | `89.46%` | `0.321151` | `56.45 s` | `17,714.8` | `1.27×` |
| MobileNetV2 · FP32 · 每卡 64（全局 128） | `0.1 / 7,820` | `91.34%` | `0.260950` | `176.59 s` | `5,662.8` | `1.44×` |
| MobileNetV2 · FP32 · 每卡 128（全局 256） | `0.2 / 3,920` | `90.10%` | `0.296891` | `163.35 s` | `6,121.8` | `1.56×` |
| MobileNetV2 · BF16 · 每卡 128（全局 256） | `0.2 / 3,920` | `89.54%` | `0.315948` | `112.06 s` | `8,923.8` | `1.52×` |

注：上表训练循环耗时包含每步主机端在线随机裁剪增强、日志输出与跨卡同步开销；不含数据读取的纯训练计算与 NCCL 扩展性基准见第 5.2 节。

---

## 5. 性能评测与耗时剖析

### 5.1 RTX 5090 单卡吞吐、卷积后端消融与 CPU 基线

单卡基准测试在官方 RTX 5090（`sm_120`，CUDA 13.1，cuDNN 9.17，PyTorch `2.10.0a0+b4e4ee81d3.nv25.12`）上采用合成批次执行完整训练步（前向、交叉熵、反向与 `SGD` 更新），预热 5 步、计时 20 步，InfiniTrain 与 PyTorch 交替运行 3 轮取中位数（明细见 [rtx5090_benchmarks_and_amp.json](results/rtx5090_benchmarks_and_amp.json)）。显存读数为 InfiniTrain `CudaCachingAllocator` 显存池峰值水位。

1. 默认自动调优模式（`--conv_backend=auto`，启用 `FindEx` 与 `SPATIAL_PERSISTENT` BN）相对同精度 PyTorch 的吞吐与显存池峰值如下：

| 模型 | 批量 | FP32 吞吐（img/s） | 相对 PyTorch FP32 | FP32 显存（MB） | FP16 吞吐（img/s） | 相对 PyTorch FP16 | BF16 吞吐（img/s） | 相对 PyTorch BF16 | BF16 显存（MB） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 32 | `6,976.0` | `100.3%` | `1,440` | `5,395.4` | `89.2%` | `5,715.3` | `99.3%` | `320` |
| ResNet-18 | 64 | `10,691.4` | `105.1%` | `1,728` | `11,415.3` | `103.2%` | `12,291.2` | `105.7%` | `480` |
| ResNet-18 | 128 | `11,884.1` | `102.4%` | `2,336` | `22,476.0` | `111.7%` | `22,930.4` | `106.3%` | `800` |
| ResNet-18 | 256 | `12,484.7` | `115.8%` | `3,424` | `25,437.9` | `101.1%` | `26,135.9` | `112.0%` | `1,184` |
| MobileNetV2 | 32 | `5,346.5` | `137.7%` | `1,600` | `3,023.7` | `92.3%` | `3,622.3` | `99.6%` | `416` |
| MobileNetV2 | 64 | `7,046.3` | `91.9%` | `2,272` | `5,934.0` | `90.8%` | `6,982.9` | `97.4%` | `800` |
| MobileNetV2 | 128 | `7,730.6` | `78.1%` | `3,648` | `11,573.7` | `98.6%` | `12,034.2` | `85.8%` | `1,280` |
| MobileNetV2 | 256 | `8,027.2` | `84.4%` | `6,336` | `12,367.1` | `81.2%` | `12,544.1` | `92.7%` | `2,528` |

即使强制开启严格确定性开关（`INFINITRAIN_DETERMINISTIC=1`），`ResNet-18` 在 `bs = 32..256` 下的 FP32 吞吐仍为 `4,719.1–7,492.8 img/s`，达到同配置确定性 PyTorch 的 `86.6%–96.5%`，高于赛题 `>= 60%` 的 cuDNN 性能参考目标；若对 `MobileNetV2` 显式指定 `--conv_backend=cudnn`，`bs = 256` 下 FP16 与 BF16 吞吐可进一步升至 `15,864.2`（`104.1%`）与 `14,842.9 img/s`（`109.6%`）。在 Tesla T4（`sm_75`）上，三轮匹配 FP32 吞吐同样达到 PyTorch 的 `85.6%–89.1%`（ResNet-18）与 `98.1%–104.6%`（MobileNetV2）。

2. 无 cuDNN 自研卷积核对比评测（RTX 5090，`bs = 32..256`）：
   - FP32 下，`ResNet-18` 使用三向 Winograd `custom` 后端吞吐为 `5,593.4–5,953.2 img/s`（约为同机自动调优 PyTorch FP32 的 `48.2%–80.4%`，高于无 cuDNN `>= 25%` 目标），相比基础 `im2col + GEMM`（`4,058.0–4,399.3 img/s`）提速 `1.27×–1.39×`；`MobileNetV2` 上结合专用逐通道卷积核后，`custom` 达到 `5,723.7–7,083.1 img/s`（PyTorch FP32 的 `60.2%–147.4%`），相比 `im2col`（`3,097.0–3,500.3 img/s`）提速 `1.85×–2.02×`。
   - 半精度 `FP16` / `BF16` 下，`MobileNetV2` 的 `custom` 后端达到 `5,421.8–9,849.7` / `6,534.5–9,832.8 img/s`（相比 `im2col` 提速 `1.91×–2.50×`）；而在 `ResNet-18` 上，由于自研 Winograd 变换域固定使用 FP32 矩阵乘防止溢出，其半精度吞吐（`5,756.0–6,553.5 img/s`）低于可直接调用 Blackwell Tensor Core 半精度 GEMM 的 `im2col`（`6,371.9–8,410.0 img/s`），反映了不同硬件代际上变换域算术强度与 Tensor Core 吞吐之间的实际权衡（在算力较低的 T4 上，Winograd FP16 仍比 `im2col` 快 `2.20×–2.47×`）。
3. 宽度缩放与 CPU 四线程吞吐：`MobileNetV2` 在 RTX 5090 `bs = 128` 下，`width_mult = 0.5 / 0.75 / 1.0 / 1.4` 的 BF16 吞吐依次为 `14,272.9 / 12,988.2 / 11,967.5 / 9,145.2 img/s`（显存 `768–1,824 MB`）。四线程 CPU FP32 短测（`bs = 32..256`，不含数据读取）中，本地 i5-12400 上 `ResNet-18` 为 `34.8–36.6 img/s`（单步 `890–7,000 ms` 量级随批量线性变化，比如 `bs=128` 约 `3,606 ms/step`，为同机 PyTorch 的 `48.6%–55.6%`），`MobileNetV2` 为 `35.5–37.5 img/s`（PyTorch 的 `59.0%–76.7%`，见 [cpu_throughput.json](results/cpu_throughput.json)）；Xeon 8358P 四线程下分别为 `23.6–25.8 img/s` 与 `46.2–48.3 img/s`。

### 5.2 双卡 `2 × RTX 5090` DDP 扩展性评测

双卡基准采用 `--mode=benchmark`（`warmup=5, measure=30, rounds=3`，计时区间末端设置跨卡同步屏障，按最慢进程测量全局吞吐），覆盖两种模型、三种精度与每卡批量 `32 / 64 / 128 / 256` 共 24 组配置（完整表格见 [rtx5090_ddp_verification_and_scaling.json](results/rtx5090_ddp_verification_and_scaling.json)）。全部 24 组中有 23 组弱扩展加速比达到 `>= 1.50×`（仅计算量最小的 `ResNet-18` FP32 `bs=32` 为 `1.41×`），弱扩展范围为 `1.41×–1.95×`（最高并行效率 `97.45%`），固定相同全局批量的强扩展加速比最高为 `1.79×`。下表列出每卡批量 `128` 与 `256` 的 12 组结果：

| 精度与模型 | 每卡批量（全局批量） | 单卡中位吞吐（img/s） | 双卡中位吞吐（img/s） | 弱扩展加速比（并行效率） | 同全局批量强扩展 | 相对同机 PyTorch 双卡 |
|---|---|---:|---:|---:|---:|---:|
| FP32 · ResNet-18 | `128 (256)` | `12,259.2` | `22,161.6` | `1.81× (90.4%)` | `1.78×` | `101.5%` |
| FP32 · ResNet-18 | `256 (512)` | `12,444.4` | `24,254.3` | `1.95× (97.5%)` | — | `117.1%` |
| FP32 · MobileNetV2 | `128 (256)` | `9,253.1` | `17,175.5` | `1.86× (92.8%)` | `1.79×` | `94.0%` |
| FP32 · MobileNetV2 | `256 (512)` | `9,603.7` | `18,372.0` | `1.91× (95.7%)` | — | `100.6%` |
| FP16 · ResNet-18 | `128 (256)` | `22,454.8` | `34,427.9` | `1.53× (76.7%)` | `1.36×` | `161.3%` |
| FP16 · ResNet-18 | `256 (512)` | `25,344.4` | `42,391.6` | `1.67× (83.6%)` | — | `94.9%` |
| FP16 · MobileNetV2 | `128 (256)` | `11,712.9` | `20,482.9` | `1.75× (87.4%)` | `1.65×` | `117.5%` |
| FP16 · MobileNetV2 | `256 (512)` | `12,402.5` | `23,322.7` | `1.88× (94.0%)` | — | `86.0%` |
| BF16 · ResNet-18 | `128 (256)` | `23,190.5` | `35,181.6` | `1.52× (75.9%)` | `1.35×` | `101.9%` |
| BF16 · ResNet-18 | `256 (512)` | `25,998.6` | `43,629.0` | `1.68× (83.9%)` | — | `99.4%` |
| BF16 · MobileNetV2 | `128 (256)` | `12,060.5` | `22,074.7` | `1.83× (91.5%)` | `1.76×` | `116.5%` |
| BF16 · MobileNetV2 | `256 (512)` | `12,535.0` | `24,159.4` | `1.93× (96.4%)` | — | `94.3%` |

### 5.3 算子级 CUDA Event 与双卡 NCCL 通信剖析

通过 `-DPROFILE_MODE=ON` 与 `--profile_report`（使用 `ScopedPauseProfiler` 隔离预热步）以及 `nsys` 采集了单卡与双卡算子耗时分解（见 [t4_operator_profiles.json](results/t4_operator_profiles.json)、[rtx5090_operator_profiles.json](results/rtx5090_operator_profiles.json) 与 [rtx5090_ddp_profiles.json](results/rtx5090_ddp_profiles.json)）：

1. 半精度 `BatchNorm2d` 直通对 `Cast` 瓶颈的消除：早期将 `BatchNorm2d` 置于强制 FP32 列表时，T4 FP16（`bs=128`）下每层卷积与 BN 之间的 `Cast` 占总设备时间的 `15.08%`（ResNet-18）和 `21.45%`（MobileNetV2）；改为半精度直通后，`Cast` 耗时分别下降 `89.03%` 与 `95.76%`，在 RTX 5090 单卡 `auto` 半精度下 `Cast` 占比仅剩 `3.0%–3.9%`。
2. 单卡 RTX 5090 计算分布（`bs=128, res=32, 10 steps`）：`ResNet-18` `auto` 总设备时间由 FP32 的 `236.7 ms` 降至 FP16 `117.8 ms` / BF16 `120.3 ms`，其中 `Conv2dBackward` 占 `47.2%–48.7%`、`Conv2dForward` 占 `23.5%–24.2%`；`MobileNetV2` 总设备时间由 FP32 `308.1 ms` 降至 BF16 `223.5 ms`（`auto`）与 `196.0 ms`（`custom`），其中 `custom` 自研逐通道与 Winograd 路径的前向总耗时（`28.1 ms`）约为 `auto`（`55.4 ms`）的一半。
3. 双卡 PCIe 通信占比变化（20 步 `nsys` 采样）：在 `2 × RTX 5090`（PCIe `NODE` 拓扑，无 NVLink）上，`ncclDevKernel_AllReduce_Sum_f32_RING_LL` 在 `ResNet-18`（20 步共 154 次归约）中的设备核耗时占比从 FP32 的 `14.1%`（中位 `58 us`）上升至 BF16 的 `25.8%`（中位 `343 us`）；在 `MobileNetV2`（104 次归约）中从 FP32 的 `3.9%` 上升至 BF16 的 `27.6%`。这定量解释了第 5.2 节中 BF16 双卡加速比（`1.52×–1.68×`）低于 FP32（`1.81×–1.95×`）的原因：半精度大幅压缩了单步前反向计算时间，而梯度桶仍在 PCIe 链路上同步 FP32 主梯度，使暴露在计算之外的通信比例上升。

---

## 6. 代码质量检查、后续计划与复现说明

### 6.1 单元测试、数据核验与 CI 静态检查

所有构建、单元测试与上游 CI 代码规范检查结果记录于 [results/quality.json](results/quality.json) 与 [results/audit.json](results/audit.json)：

- C++ / CUDA GoogleTest（CTest）：在物理 `2 × RTX 5090` 上共发现 `368` 项测试，`348` 项通过、`20` 项按硬件/模型条件正常跳过、`0` 项失败（其中双卡一致性测试 `DdpVisionCUDA.TwoGpuEquivalence` 实机执行通过，`gtest_ddp_vision --gtest_repeat=3` 连续三轮全部通过，`GPT-2` / `LLaMA-3` / `MNIST` 既有回归测试均无破坏）；在 Xeon Linux 纯 CPU 构建（`-DUSE_CUDA=OFF`）下 `322 / 342` 通过、`20` 跳过、`0` 失败；在本地 Windows MinGW CPU 构建下 `321 / 339` 通过、`18` 跳过、`0` 失败；`-DUSE_CUDNN=OFF` 纯自研 CUDA 构建下 `Conv2d` 测试 `9 / 10` 通过、`1` 跳过、`0` 失败。
- Python 测试与离线数据审计：`scripts/pytorch_ref` 下共 `35` 项 Python `unittest` 全部通过；`audit_results.py` 独立解压并重算仓库内全部 `15` 组对齐矩阵共 `115,020` 条检查记录（`114,990` 条数值重算 + `30` 条轨迹下降标志），校验分位数单调性与 SHA-256 摘要一致，退出码为 0；`audit_training.py` 核验训练日志中的余弦学习率、吞吐与独立评估损失一致性，退出码为 0。
- 上游 CI 静态门禁：全库通过 `clang-format 16.0.6`（`376 / 376` 文件）、`black`（`39 / 39` Python 文件及 `docs/vision/render_midterm.py`）、`clang-tidy 18.1.3 + InfiniTrainTidy.so`（`223 / 223` 编译单元零警告，严格遵守头文件禁止非模板成员函数实现及 `kCamelCase` 枚举命名规范）与 `IWYU 0.21`（Clang 17，`199 / 199` 翻译单元零缺失或冗余头文件）。

### 6.2 现存局限与终期前迭代计划

在中期提交至终期截止（`2027-01-21`）期间，计划围绕以下三方面继续改进：

1. 跟进上游 PR 代码评审：根据维护者与 Reviewer 对算子接口边界、目录组织、内存分配与单元测试的反馈意见持续迭代提交，保持分支与上游 `master` 干净变基兼容。
2. 改善 `MobileNetV2` 训练态与 CPU 数值对齐：单层回放对比 `MobileNetV2` 首层逐通道卷积与 BN 反向在 cuDNN 下的归约差异，减小首层缩放梯度与 10 步轨迹偏差；优化 CPU 卷积前向累加精度（如分段高精度累加），降低多线程下 `ReLU` / `ReLU6` 零点附近的导数翻转概率。
3. 半精度双卡通信与自研核进一步优化：评估在混合精度 DDP 中支持半精度梯度桶通信或优化桶大小以降低 PCIe 链路上的 `AllReduce` 占比，并探索在支持 Tensor Core 的架构上为自研 Winograd 路径引入半精度变换域矩阵乘选项。

### 6.3 构建与实验复现命令

从仓库根目录执行。首次构建前需初始化子模块（`.gitmodules` 默认使用 SSH URL，可通过 git URL 替换走 HTTPS 拉取）：

```bash
git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive

# 1. CUDA 构建（RTX 5090 设 -DCMAKE_CUDA_ARCHITECTURES=120，T4 设 75；纯 CPU 构建将 USE_CUDA/USE_NCCL 设为 OFF）
export NVIDIA_TF32_OVERRIDE=0
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON -DUSE_CUDNN=ON -DUSE_NCCL=ON -DUSE_OMP=ON -DBUILD_TEST=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j"$(nproc)"

# 2. 运行 C++ / CUDA 单元测试、Python 单元测试与离线结果审计
ctest --test-dir build --no-tests=error --output-on-failure
python3 -m unittest discover -s scripts/pytorch_ref -t . -p 'test_*.py'
python3 scripts/pytorch_ref/audit_results.py
python3 scripts/pytorch_ref/audit_training.py

# 3. 准备离线 CIFAR-10 二进制数据并执行单卡 20 轮训练（ResNet-18 与 MobileNetV2）
python3 scripts/pytorch_ref/prepare_cifar10.py --out data/cifar10
./build/cifar10 --mode=train --device=cuda --model=resnet18 --conv_backend=cudnn \
  --data_dir=data/cifar10 --batch_size=128 --epochs=20 --lr=0.1 --momentum=0.9 \
  --weight_decay=5e-4 --seed=2026 --augment=true --save_dir=build/rn18_run --save_every=1955
./build/cifar10 --mode=train --device=cuda --model=mobilenetv2 --conv_backend=auto \
  --data_dir=data/cifar10 --batch_size=128 --epochs=20 --lr=0.1 --momentum=0.9 \
  --weight_decay=5e-4 --seed=2026 --augment=true --save_dir=build/mbv2_run --save_every=1955

# 4. PyTorch 权重双向转换、独立测试集评估与冷启动续训校验
python3 scripts/pytorch_ref/convert_weights.py to-torch --model resnet18 \
  --input build/rn18_run/step_007820/rank_000000/model.ckpt --batches 7820 \
  --output example/cifar10/weights/rn18.pt
python3 scripts/pytorch_ref/convert_weights.py to-native --model resnet18 \
  --input example/cifar10/weights/rn18.pt --output example/cifar10/weights/rn18.bin
./build/cifar10 --mode=eval --device=cuda --model=resnet18 \
  --model_weights=example/cifar10/weights/rn18.bin --data_dir=data/cifar10 --batch_size=64
python3 scripts/pytorch_ref/check_train_resume.py --exe build/cifar10 --device cuda \
  --model resnet18 --out build/check_resume_rn18

# 5. 同版本 cuDNN 28 场景数值对齐矩阵与单卡多后端吞吐评测（报告目录须为新路径）
bash scripts/vision_match_cudnn.sh \
  bash scripts/vision_model_matrix.sh cuda build/matrix_cuda example/cifar10/weights/gpu_ref
bash scripts/vision_benchmark_cuda.sh build/bench_cuda

# 6. 双卡 2-GPU DDP 分片/梯度/续训一键校验、双卡 20 轮训练与双卡吞吐基准
python3 -m scripts.pytorch_ref.check_ddp --out build/check_ddp_2gpu
./build/infini_run --nproc_per_node=2 ./build/cifar10 --mode=train --device=cuda \
  --model=resnet18 --data_dir=data/cifar10 --batch_size=128 --epochs=20 --lr=0.2 \
  --ddp_verify_shards=true
./build/infini_run --nproc_per_node=2 ./build/cifar10 --mode=benchmark --device=cuda \
  --model=resnet18 --dtype=bfloat16 --bench_batch_sizes=32,64,128,256
```
