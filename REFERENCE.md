# 参考来源与依赖说明

## 1. 赛题依据与上游基线

- 本项目对应启元人工智能大赛训练系统赛道 `T2-2-2`，题名为“InfiniTrain 视觉模型训练支持”。提交格式依据[大赛官网](https://www.infinitensor.com/contests/autumn2026)的指南，技术细则和误差阈值采用本地留存的[赛题原文](https://gxtctab8no8.feishu.cn/wiki/KKkFw60JfiP9NokIuiScjxaFnsd)与[误差表](https://gxtctab8no8.feishu.cn/wiki/KKkFw60JfiP9NokIuiScjxaFnsd#MNGDdNkQrof6gdxlE2bcQscDnqg)。本轮未能在线确认表格是否更新。另见[训练赛道基础指南](https://gxtctab8no8.feishu.cn/docx/GPqidVVauoCijCxqYyLcOYGqnrh)。
- **框架基线**：本分支基于 `InfiniTensor/InfiniTrain` 上游提交 `9df8a0ce764ca5976d24911c77b763a3a8004c87` 派生，复用框架现有的 `Tensor`、`Autograd`、`Module`、`Dispatcher`、`Autocast`、`Checkpoint`、`LRScheduler` 与 CMake 构建及测试体系，在其上独立补齐视觉算子、CPU/CUDA/PTX 内核、混合精度支持、CIFAR-10 训练管线与单机双卡同步。[上游基线快照](https://github.com/InfiniTensor/InfiniTrain/tree/9df8a0ce764ca5976d24911c77b763a3a8004c87)
- **公开同题参考**：前期方案调研阶段查阅了同题公开提交（[PR #278](https://github.com/InfiniTensor/InfiniTrain/pull/278)、[PR #281](https://github.com/InfiniTensor/InfiniTrain/pull/281)、[PR #283](https://github.com/InfiniTensor/InfiniTrain/pull/283)）以梳理验收口径与关键测量维度；本分支全部代码实现、对齐脚本、性能实测与技术报告均为本项目独立完成。

## 2. 数据集与视觉模型结构

- **CIFAR-10**：由 Alex Krizhevsky、Vinod Nair 与 Geoffrey Hinton 发布。`example/cifar10/scripts/prepare_data.py` 支持多伦多大学官方二进制压缩包（MD5 `c32a1d4ab5d03f1284b67883e8d87530`）或官方 Python 压缩包（MD5 `c58f30108f718f92721af3b95e74349a`），校验 MD5 后转换并逐文件验证 6 份标准二进制分片的 SHA-256。[CIFAR-10 官方说明](https://www.cs.toronto.edu/~kriz/cifar.html)
- **ResNet-18（CIFAR 版）**：依据 He 等人的残差网络结构设计，采用面向 32×32 输入的 3×3 stride=1 Stem、四个 BasicBlock Stage、1×1 Projection Shortcut、全局平均池化与 10 类分类头。[Deep Residual Learning for Image Recognition (arXiv:1512.03385)](https://arxiv.org/abs/1512.03385) · [torchvision ResNet](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py)
- **MobileNetV2（`width_mult=1.0`）**：依据 Sandler 等人的倒残差与线性瓶颈结构，采用 CIFAR 3×3 stride=1 Stem、1×1 扩展、3×3 Depthwise 分组卷积、1×1 线性投影、全局平均池化与 10 类分类头。[MobileNetV2: Inverted Residuals and Linear Bottlenecks (arXiv:1801.04381)](https://arxiv.org/abs/1801.04381) · [torchvision MobileNetV2](https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv2.py)

## 3. 数值参照与底层基础库

- **PyTorch 参照语义**：使用独立进程的 PyTorch（RTX 5090 环境实测 `PyTorch 2.12.1+cu130`）作为数值对齐与吞吐基准参照；`Conv2d`、`BatchNorm2d`（训练态有偏方差归一化 + 无偏方差更新 `running_var`、评估态冻结）、动量 `SGD`、`DistributedDataParallel` 与 `torch.amp.autocast` 等接口参考官方文档。具体支持范围、局部 BN 与误差限制见[中期技术说明](example/cifar10/MIDTERM.md)。[torch.nn.Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) · [torch.nn.BatchNorm2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html) · [torch.optim.SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html) · [DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) · [CUDA Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/amp.html)
- **CPU 基础计算库**：通用 CPU 路径复用仓库内置的 Eigen 子模块（`third_party/eigen`），用于跨平台 FP32 卷积与矩阵运算。[Eigen](https://libeigen.gitlab.io/)。Apple arm64 采用 [Accelerate](https://developer.apple.com/accelerate/) 与 [SLEEF 3.9.0](https://github.com/shibatch/sleef) 数学库。Linux x86-64 的历史 CPU 对照使用 [oneMKL](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html) 2024.2.0 和 SLEEF。归档版本与校验值见 [prepare_cpu_math.py](example/cifar10/scripts/prepare_cpu_math.py)。
- **CUDA / 通信 / 性能剖析基础库（NVIDIA RTX 5090 `sm_120`, CUDA 13.0）**：
  - **cuDNN 9.20.0 Backend API**：用于严格 FP32 确定性卷积引擎自动选择（`CUDNN_HEUR_MODE_B`、`det=1`、禁用 TF32）、BF16/FP16 NHWC Tensor Core 卷积路径以及 `BatchNorm2d` 空间归一化。[cuDNN Backend / Graph API](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html)
  - **cuBLAS 13.1.1**：采用 `CUBLAS_COMPUTE_32F_PEDANTIC` 执行严格 FP32 线性层、通用 1×1 卷积权重梯度与 stride-2 卷积 Im2Col GEMM。[cuBLAS API](https://docs.nvidia.com/cuda/cublas/index.html)
  - 本次双卡实测使用 NCCL 2.29.7。两进程用同种子初始化，按类型广播 BN 缓冲区，使用样本加权的 PreMulSum 和 FP32 梯度分桶归约。NCCL 2.28.3 对应早期实验。[集体通信](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html) · [CUDA Graph](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html) · [NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-min-ctas)
  - **CUDA Graph & Nsight Systems / CUPTI / Perfetto**：用于训练步全图捕获、重放与异步传输。V8 的单卡测量分别使用 `--cuda-graph-trace=node` 和 `--cuda-graph-trace=graph` 检查节点及整图时间线。[CUDA Graph API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html) · [Perfetto Trace Format](https://perfetto.dev/docs/)
- 通信参数名称参考 [NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。分布式对照的侧流预热、捕获和退出步骤参考 [PyTorch CUDA Graph 与 DDP](https://docs.pytorch.org/docs/stable/notes/cuda.html#usage-with-distributeddataparallel)。性能分析使用 [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)，显存访存检查使用 [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)。辅助验证、数据处理及绘图使用 [NumPy](https://numpy.org/)、[Matplotlib](https://matplotlib.org/) 与 [PyTorch FX](https://docs.pytorch.org/docs/stable/fx.html)，本轮 PDF 使用 [ReportLab](https://docs.reportlab.com/) 排版。
- **自研内联 PTX 与融合内核**：`FusedAddReLU`、`FusedBatchNorm2dReLU`、`FusedMomentumSgdKernel`、3×3 Depthwise Conv2d（前向 / `dX` / `dW`）、Stem 共享内存 `wgrad`、Warp 归约全局平均池化、`float4` 向量化短行交叉熵与梯度累加均由本项目在 `infini_train/src/kernels/cuda/` 下自主实现。

## 4. 大模型辅助说明

- 代码实现、性能调优、测试排查与技术文档整理使用了大模型辅助。GPT-6.3 Astra 和 Gemini Neon 分别独立评审了代码与赛题材料。
- 参赛成员郑昱（`zy0521QAQ`）负责设计取舍、人工审查、实验复核与最终提交。自动化检查与模型评审不能替代参赛者的设计和审核。
