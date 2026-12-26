# 参考资料与第三方库说明 (References)

本项目在 `InfiniTensor/InfiniTrain` 框架基础上扩展小型视觉模型训练支持，以下列出所有参考的论文、开源实现与底层加速库，遵循赛题透明披露要求：

## 1. 模型结构与论文参考
- **ResNet-18 (CIFAR-10 变体)**：He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016（首层采用 `3×3 conv, stride=1, padding=1` 且去除首层 MaxPool，适配 `32×32` 输入）。
- **MobileNetV2**：Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018（CIFAR-10 适配版，`width_mult=1.0`，stem 与首组 stride 调整为 1 以保留空间分辨率）。
- **Batch Normalization**：Ioffe & Szegedy, *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*, ICML 2015（训练态采用有偏方差做归一化、无偏方差更新 `running_var`，与 PyTorch 行为严格对齐）。
- **Kaiming Initialization**：He et al., *Delving Deep into Rectifiers*, ICCV 2015。
- **CIFAR-10 数据集**：Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009（使用官方二进制格式 `cifar-10-batches-bin`）。

## 2. 底层计算与通信库使用说明（赛题明确允许并要求披露）
- **NVIDIA cuDNN 9.7 (`USE_CUDNN=ON`, 可选开关)**：用于 `Conv2dBackend::kCudnn` 路径的前向/反向卷积计算（FP32 模式下设置 `CUDNN_FMA_MATH` 保证数值对齐，并在线程局部缓存 Descriptor 与 `cudnnGetConvolution*Algorithm_v7` 搜索结果以消除每步 CPU 开销）。
- **NVIDIA cuBLAS（通过 InfiniTrain 现有 `Gemm` 算子调用）**：用于自研 `Conv2dBackend::kIm2Col` 路径的 1×1 零拷贝 Strided-Batched GEMM 与分块 `im2col + GEMM` 卷积实现。
- **NVIDIA CUB**：用于 CUDA `BatchNorm2d` 两遍归约、`AdaptiveAvgPool2d` GAP 快速路径及 `DepthwiseConv2d` 权重梯度的块内规约（`cub::BlockReduce`）。
- **NVIDIA NCCL（通过 InfiniTrain 现有 `DistributedDataParallel` / `ProcessGroup` 调用）**：用于双卡 RTX 5090 DDP 梯度同步（`AllReduce`）与初始权重/Buffer 广播（`Broadcast`）。
- **Eigen 3.4.1**：用于 CPU 端 `Conv2d` 的 `im2col + GEMM` 与 1×1 直接 GEMM 矩阵乘加速。
- **OpenMP**：用于 CPU 视觉算子（`Conv2d`、`BatchNorm2d`、`MaxPool2d`、`AdaptiveAvgPool2d`、`ReLU`/`ReLU6`）的多核并行加速。

## 3. 数值对齐与性能基准参考框架
- **PyTorch 2.6.0 (`nv25.01`, CUDA 12.8, cuDNN 9.7)**：用于 [example/cifar10/scripts/pytorch_models.py](example/cifar10/scripts/pytorch_models.py)、[example/cifar10/scripts/align_verify.py](example/cifar10/scripts/align_verify.py) 与 [example/cifar10/scripts/benchmark_pytorch.py](example/cifar10/scripts/benchmark_pytorch.py) 中的黄金参考模型、逐层误差统计及同硬件吞吐/显存对比。
