# 参考资源说明（REFERENCE.md）

本 PR（2026 秋季启元人工智能大赛 — 训练系统赛道 赛题二 `T2-2-2`：InfiniTrain 小型视觉模型训练支持）由参赛小组 **cc（成员：夏天泽，GitHub ID：`Mukayi`）** 基于 `InfiniTensor/InfiniTrain` 官方主干独立设计与实现。全部新增算子的 CPU/CUDA 前反向内核、Autograd 封装、Module 状态与缓冲管理、SGD 优化器与混合精度支持、CIFAR-10 数据加载与 DDP 训练示例、Checkpoint 读写及数值对齐与性能脚本均未抄袭其他参赛作品，且全程**未链接 cuDNN**。

以下按比赛要求如实披露实现过程中参考的学术论文、框架接口文档、数据集规范及所调用的基础计算库：

## 1. 公开论文与算法参考

1. **Deep Residual Learning for Image Recognition (ResNet)**
   - 链接：https://arxiv.org/abs/1512.03385
   - 参考内容：ResNet-18 的 `BasicBlock` 结构与 CIFAR-10 变体（`3×3, stride=1` 首层卷积且去除首层 `MaxPool2d`）。
2. **MobileNetV2: Inverted Residuals and Linear Bottlenecks**
   - 链接：https://arxiv.org/abs/1801.04381
   - 参考内容：`InvertedResidual`（Expand 1×1 → Depthwise 3×3 → Project 1×1）结构、`ReLU6` 与 CIFAR-10 步幅适配配置（`width_mult = 1.0`）。
3. **Batch Normalization**
   - 论文：Ioffe & Szegedy, *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*, ICML 2015
   - 参考内容：训练态与评估态统计量行为及批量归一化反向梯度推导。
4. **Kaiming Initialization**
   - 论文：He et al., *Delving Deep into Rectifiers*, ICCV 2015
   - 参考内容：卷积层 `kaiming_normal_` 权重初始化公式。
5. **Fast Algorithms for Convolutional Neural Networks (Winograd)**
   - 论文：Lavin & Gray, CVPR 2016
   - 参考内容：FP32 `3×3` 步幅 1 卷积的 Winograd `F(2×2, 3×3)` 变换矩阵与算法原理（本仓库 `conv2d_winograd.{cuh,cu}` 为独立编写实现）。

## 2. 参考框架与数据集规范

1. **PyTorch & TorchVision 官方文档与参考实现**
   - 链接：https://docs.pytorch.org/docs/stable/nn.html 、https://github.com/pytorch/pytorch 、https://github.com/pytorch/vision
   - 开源协议：BSD-3-Clause
   - 参考内容：`Conv2d`、`BatchNorm2d`、`MaxPool2d`、`AdaptiveAvgPool2d`、`ReLU`、`ReLU6`、`Flatten`、`SGD` 与 `Module::train/eval` 的接口语义和数学定义；同时在 `example/cifar10/scripts/` 中以 PyTorch 2.6 作为数值对齐与性能基准的黄金参考。
2. **CIFAR-10 官方二进制数据集格式**
   - 链接：https://www.cs.toronto.edu/~kriz/cifar.html
   - 参考内容：`data_batch_{1..5}.bin` 与 `test_batch.bin` 的二进制布局（每样本 `1 byte label + 3072 bytes CHW uint8`）。

## 3. 所调用的底层基础库（均为仓库既有依赖）

- **NVIDIA cuBLAS**：用于 CUDA 端 `Conv2d` 的 `1×1` 点卷积、Winograd 变换域批量矩阵乘及通用 `im2col + GEMM` 路径；**未链接或调用 cuDNN**。
- **NVIDIA NCCL**：通过 InfiniTrain 现有 `ProcessGroup` / `DistributedDataParallel` 调用，用于双卡 DDP 梯度同步（`AllReduce`）与初始参数/缓冲广播（`Broadcast`）。
- **Eigen 3.4.1**：用于 CPU 端 `Conv2d` 矩阵乘计算。
- **OpenMP**：用于 CPU 端视觉算子与数据加载的多线程加速。
