# 参考来源与依赖说明

## 1. 赛题依据与上游基线

- **赛题规范**：2026 秋季启元人工智能大赛 · 训练系统赛道 `T2-2-2`（小型视觉模型训练支持），训练配方、模型范围、严格 FP32 数值阈值、双卡分片与断点验收口径均依据官方指南与赛题原文。[训练赛道基础指南](https://gxtctab8no8.feishu.cn/docx/GPqidVVauoCijCxqYyLcOYGqnrh) · [T2-2-2 赛题原文](https://gxtctab8no8.feishu.cn/wiki/KKkFw60JfiP9NokIuiScjxaFnsd)
- **框架基线**：本分支基于 `InfiniTensor/InfiniTrain` 上游提交 `9df8a0ce764ca5976d24911c77b763a3a8004c87` 派生，复用框架现有的 `Tensor`、`Autograd`、`Module`、`Dispatcher`、`Autocast`、`Checkpoint`、`LRScheduler` 与 CMake 构建及测试体系，在其上独立补齐视觉算子、CPU/CUDA/PTX 内核、混合精度支持、CIFAR-10 训练管线与单机双卡同步。[上游基线快照](https://github.com/InfiniTensor/InfiniTrain/tree/9df8a0ce764ca5976d24911c77b763a3a8004c87)
- **公开同题参考**：前期方案调研阶段查阅了同题公开提交（[PR #278](https://github.com/InfiniTensor/InfiniTrain/pull/278)、[PR #281](https://github.com/InfiniTensor/InfiniTrain/pull/281)、[PR #283](https://github.com/InfiniTensor/InfiniTrain/pull/283)）以梳理验收口径与关键测量维度；本分支全部代码实现、对齐脚本、性能实测与技术报告均为本项目独立完成。

## 2. 数据集与视觉模型结构

- **CIFAR-10**：由 Alex Krizhevsky、Vinod Nair 与 Geoffrey Hinton 发布。`example/cifar10/scripts/prepare_data.py` 支持多伦多大学官方二进制压缩包（MD5 `c32a1d4ab5d03f1284b67883e8d87530`）或官方 Python 压缩包（MD5 `c58f30108f718f92721af3b95e74349a`），校验 MD5 后转换并逐文件验证 6 份标准二进制分片的 SHA-256。[CIFAR-10 官方说明](https://www.cs.toronto.edu/~kriz/cifar.html)
- **ResNet-18（CIFAR 版）**：依据 He 等人的残差网络结构设计，采用面向 32×32 输入的 3×3 stride=1 Stem、四个 BasicBlock Stage、1×1 Projection Shortcut、全局平均池化与 10 类分类头。[Deep Residual Learning for Image Recognition (arXiv:1512.03385)](https://arxiv.org/abs/1512.03385) · [torchvision ResNet](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py)
- **MobileNetV2（`width_mult=1.0`）**：依据 Sandler 等人的倒残差与线性瓶颈结构，采用 CIFAR 3×3 stride=1 Stem、1×1 扩展、3×3 Depthwise 分组卷积、1×1 线性投影、全局平均池化与 10 类分类头。[MobileNetV2: Inverted Residuals and Linear Bottlenecks (arXiv:1801.04381)](https://arxiv.org/abs/1801.04381) · [torchvision MobileNetV2](https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv2.py)

## 3. 数值参照与底层基础库

- **PyTorch 参照语义**：使用独立进程的 PyTorch（RTX 5090 环境实测 `PyTorch 2.12.1+cu130`）作为数值对齐与吞吐基准参照；`Conv2d`、`BatchNorm2d`（训练态有偏方差归一化 + 无偏方差更新 `running_var`、评估态冻结）、动量 `SGD`、`DistributedDataParallel` 与 `torch.amp.autocast` 语义均对齐 PyTorch 官方文档。[torch.nn.Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) · [torch.nn.BatchNorm2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html) · [torch.optim.SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html) · [DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) · [CUDA Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/amp.html)
- **CPU 基础计算库**：通用 CPU 路径复用仓库内置的 Eigen 子模块（`third_party/eigen`），用于跨平台 FP32 卷积与矩阵运算。[Eigen](https://libeigen.gitlab.io/)
- **CUDA / 通信 / 性能剖析基础库（NVIDIA RTX 5090 `sm_120`, CUDA 13.0）**：
  - **cuDNN 9.20.0 Backend API**：用于严格 FP32 确定性卷积引擎自动选择（`CUDNN_HEUR_MODE_B`、`det=1`、禁用 TF32）、BF16/FP16 NHWC Tensor Core 卷积路径以及 `BatchNorm2d` 空间归一化。[cuDNN Backend / Graph API](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html)
  - **cuBLAS 13.1.1**：采用 `CUBLAS_COMPUTE_32F_PEDANTIC` 执行严格 FP32 线性层、通用 1×1 卷积权重梯度与 stride-2 卷积 Im2Col GEMM。[cuBLAS API](https://docs.nvidia.com/cuda/cublas/index.html)
  - **NCCL 2.28.3**：用于单机双卡 DDP 的参数/缓冲区广播与单次连续扁平梯度缓冲区 `ncclAllReduce`（兼容 CUDA Graph 捕获与样本加权 PreMulSum）。[NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html) · [NCCL with CUDA Graphs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html)
  - **CUDA Graph & Nsight Systems / CUPTI / Perfetto**：用于单卡与双卡全图单次捕获及步首异步传输重叠执行，以及 `--cuda-graph-trace=node` 级算子时间线采集与验证。[CUDA Graph API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html) · [Perfetto Trace Format](https://perfetto.dev/docs/)
- **自研内联 PTX 与融合内核**：`FusedAddReLU`、`FusedBatchNorm2dReLU`、`FusedMomentumSgdKernel`、3×3 Depthwise Conv2d（前向 / `dX` / `dW`）、Stem 共享内存 `wgrad`、Warp 归约全局平均池化、`float4` 向量化短行交叉熵与梯度累加均由本项目在 `infini_train/src/kernels/cuda/` 下自主实现。

## 4. 辅助开发工具声明

- **Codex** 与 **Antigravity** 参与了本项目的代码实现、算子与 CUDA Graph 性能调优、测试排查及技术文档整理。
- 参赛成员 **郑昱（`zy0521QAQ`）** 负责全部工作的整体设计、人工审查、实验复核与最终提交。
