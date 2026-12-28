# REFERENCE.md — 启元 2026 秋季赛 · 赛道 3（T2-2-2：InfiniTrain 视觉模型训练支持）参考资源说明

> **参赛队伍**：和光（浙江大学）— 李奥科（队长，`huier5635-cmd`）、林翰（`lh250720`）  
> **配套文件**：本文件与已签署的 `HONOR_CODE.md` 一同提交。

## 原创性声明

本次赛题提交的全部视觉算子（CPU / CUDA / PTX）、Autograd 反向节点与就地累加机制、NN Module（`Conv2d`、`BatchNorm2d`、`MaxPool2d`、`AvgPool2d`、`AdaptiveAvgPool2d`、`ReLU`、`ReLU6`、`Dropout`）、`SGD` 优化器、后端中立 CUDA Graph 接口、分布式 Checkpoint 扩展、异步 `VisionBatchLoader` 数据管线以及 ResNet-18 / MobileNetV2 模型与全套单测均为和光团队在比赛期间独立设计与自主编码实现，**零 cuDNN 依赖，未复制任何第三方闭源或受限开源项目的代码片段**。

在算法数学推导、接口语义对齐、精度基线评测与硬件编程规范方面，本队参考了以下公开文献、官方文档与框架基线，按诚信守则第二条要求逐项完整披露如下：

---

## 参考资源逐项陈述

### 资源 1：InfiniTensor / InfiniTrain（赛题指定基线框架）
1. **参考开源项目/资源名称**：InfiniTrain (`v0.7.0`, commit `9df8a0ce764ca5976d24911c77b763a3a8004c87`)
2. **参考资源链接**：https://github.com/InfiniTensor/InfiniTrain
3. **参考的具体内容**：框架张量与自动微分注册机制（`infini_train/include/autograd/function.h`、`infini_train/include/dispatcher.h`）、`nn::Module` / `optimizers::Optimizer` 基类接口、`core::DeviceGuardImpl` 抽象层、既有 `example/mnist/` 与 `example/gpt2/` 示例结构及 CI 门禁配置（`.github/workflows/{format-check,clang-tidy,iwyu}.yaml`）。
4. **本队的独立开发、修改与优化说明**：严格在赛题指定基线上从零补齐现代卷积视觉算子栈（CPU OpenMP + CUDA/PTX）、ResNet-18 & MobileNetV2 完整训练链路与统一 `example/cifar10/` 入口；同时修复上游 7 处底层框架缺陷（`init.cc` OpenMP RNG 竞态、`cross_entropy.cu` GPU 归约、`accumulate.cc` 混精梯度累加、`module.cc` Train/Eval 与整型 buffer 保护、`function.cc` CoW 与 `BackwardWithAccum()`、`device_guard` 后端中立纯 CUDA Graph、分布式 Checkpoint SGD/BN/RNG 持久化）。
5. **开源协议类型**：Apache-2.0（以仓库 `LICENSE` 为准）。
6. **其他补充说明**：新增与修改代码全部通过仓库原生 `clang-format-16` / `black`、`clang-tidy-18 + InfiniTrainTidy.so` 与 `iwyu_tool --error=1` 三项门禁，零回归既有 LLM / MNIST 测试。

### 资源 2：PyTorch 与 Torchvision（公开 API 语义对照与数值参考基线）
1. **参考开源项目/资源名称**：PyTorch 2.6 & Torchvision 官方文档与模型定义规范
2. **参考资源链接**：https://pytorch.org/docs/stable/ 与 https://pytorch.org/vision/stable/models.html
3. **参考的具体内容**：`torch.nn.{Conv2d, BatchNorm2d, MaxPool2d, AvgPool2d, AdaptiveAvgPool2d, ReLU, ReLU6, Dropout}`、`torch.optim.SGD`、`torch.amp.autocast` 的数学定义、默认超参与 Bessel 校正公式；`torchvision.models.{resnet18, mobilenet_v2}` 的标准层拓扑与 `StateDict()` 键名约定（仅用作数值对齐脚本 `example/cifar10/align_pytorch.py` 的参考对照，未复制 PyTorch/ATen C++/CUDA 实现代码）。
4. **本队的独立开发、修改与优化说明**：全部算子、反向传播及 ResNet-18 / MobileNetV2 均以原生 InfiniTrain C++/CUDA/PTX 独立编写；跨层融合算子 `FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d` 与 `FusedBatchNorm2dReLUConv3x3` 在 100% 保持原 `StateDict()` 键名不变的前提下消除中间显存并大幅超越 PyTorch 2.6 + cuDNN 9 吞吐。
5. **开源协议类型**：BSD-3-Clause。
6. **其他补充说明**：PyTorch 2.6 仅用于 `align_pytorch.py` 精度对齐测试与同机吞吐/显存基准对比。

### 资源 3：NVIDIA CUDA / PTX ISA / cuBLAS / cuBLASLt / CUB / NCCL 官方编程文档
1. **参考开源项目/资源名称**：NVIDIA CUDA C++ Programming Guide, PTX ISA (CUDA 12.8), cuBLASLt User Guide, CUB & NCCL 2.26 Documentation
2. **参考资源链接**：https://docs.nvidia.com/cuda/ 与 https://docs.nvidia.com/deeplearning/nccl/
3. **参考的具体内容**：`sm_89` / Blackwell `sm_120` 硬件指令与 Runtime API 规范（CUDA Stream Capture & Graph APIs、`cudaFuncGetAttributes`、`cudaFuncAttributeMaxDynamicSharedMemorySize`、`__launch_bounds__`、`__shfl_down_sync`/`__shfl_up_sync`、`cp.async`、`ldmatrix.sync.aligned.m8n8.x4{.trans}.shared.b16`、`mma.sync.aligned.m16n8k16` / `m16n8k8`、`__ldcs` 流式缓存驱逐、cuBLASLt GEMM 调优参数、CUB `BlockReduce` 及 NCCL 2.26 集合通信接口）。
4. **本队的独立开发、修改与优化说明**：完全自主设计并实现全套零 cuDNN 视觉 CUDA/PTX 核簇（Winograd36、Direct1x1、DirectConv3x3S2P1、CIFAR Stem、`FusedBnDwBn`、`FusedBnReluConv3x3`），针对 RTX 5090 `sm_120` 设计 96 MB L2 分块策略与 V26 `uint4 x_raw[2]` 寄存器打包以消除 `REG:142` 驻留悬崖，并在消费级 2×RTX 5090 上定位并通过官方 `NCCL 2.26.5` 根治 `NCCL 2.25.1` 共享内存越界崩溃。
5. **开源协议类型**：NVIDIA CUDA / NCCL 官方文档与标准库许可（系统预装运行库）。
6. **其他补充说明**：未使用 cuDNN 或任何闭源视觉算子库。

### 资源 4：公开学术论文（模型架构、Winograd 卷积与 BatchNorm 数值算法）
1. **参考开源项目/资源名称**：
   - ResNet & Kaiming Init：Kaiming He et al., *Deep Residual Learning for Image Recognition* (CVPR 2016) & *Delving Deep into Rectifiers* (ICCV 2015)
   - MobileNetV2：Mark Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks* (CVPR 2018)
   - Winograd 卷积与低精度数值稳定性：Andrew Lavin & Scott Gray, *Fast Algorithms for Convolutional Neural Networks* (CVPR 2016)；Barabasz, Gregg & Anderson, *Error Analysis and Improving the Accuracy of Winograd Convolution for Deep Neural Networks* (ACM TACO 2020)
   - BatchNorm 与数值稳定方差归约：Sergey Ioffe & Christian Szegedy, *Batch Normalization* (ICML 2015)；Chan, Golub & LeVeque, *Updating Formulae and a Pairwise Algorithm for Computing Sample Variances* (1979)
2. **参考资源链接**：https://arxiv.org/abs/1512.03385 、https://arxiv.org/abs/1502.01852 、https://arxiv.org/abs/1801.04381 、https://arxiv.org/abs/1509.09308 、https://doi.org/10.1145/3380962
3. **参考的具体内容**：上述论文中的标准网络结构公式、Fan-Out 初始化方差公式、Winograd `F(2×2, 3×3)` 与 `F(4×4, 3×3)` 变换矩阵（含 $(0, \pm 3/4, \pm 3/2, \infty)$ 条件数优化插值点）以及移位/Welford 并行方差与反向梯度公式。
4. **本队的独立开发、修改与优化说明**：基于上述数学公式独立编写全套 CPU/CUDA 核函数，并将 `F(4×4, 3×3)` 与 1-Launch `V`-Cache、纯 PTX `Winograd36` 矩阵乘、L2 分块及 `Conv+BN` 融合统计结合落地至 InfiniTrain。
5. **开源协议类型**：公开学术论文（算法公式与数学推导）。
6. **其他补充说明**：所有数学实现均通过与 PyTorch 2.6 FP32 逐层对齐验证（`loss diff = 2.38e-7`）。

### 资源 5：CIFAR-10 公开基准数据集
1. **参考开源项目/资源名称**：CIFAR-10 Binary Dataset（Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009）
2. **参考资源链接**：https://www.cs.toronto.edu/~kriz/cifar.html
3. **参考的具体内容**：标准 50,000 训练 / 10,000 测试 `32×32×3` 图像二进制数据格式（归档 MD5 `c32a1d4ab5d03f1284b67883e8d87530`）。
4. **本队的独立开发、修改与优化说明**：独立编写 C++ `CIFAR10Dataset` 与零 OpenMP CFS 抖动常驻异步 `VisionBatchLoader` 实现随机翻转、随机裁剪与通道标准化；仓库中不包含数据集大文件。
5. **开源协议类型**：公开学术研究基准数据集。
6. **其他补充说明**：训练与评测严格遵守训练集/测试集划分，无数据泄漏。
