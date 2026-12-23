# 参考来源与依赖说明（REFERENCE）

本文件为 [HONOR_CODE.md](HONOR_CODE.md) 所提及的引用清单，列出 T2-2-2「InfiniTrain 小型视觉模型训练支持」实现过程中参考的公开资料、上游代码与基础库。

## 1. 赛题依据与上游基线

- **赛题与提交规范**：[2026 秋季启元人工智能大赛官网](https://www.infinitensor.com/contests/autumn2026)、[大赛指南](https://gxtctab8no8.feishu.cn/docx/GPqidVVauoCijCxqYyLcOYGqnrh)、[T2-2-2 赛题文档](https://gxtctab8no8.feishu.cn/wiki/KKkFw60JfiP9NokIuiScjxaFnsd)。
- **上游框架基线**：[InfiniTensor/InfiniTrain](https://github.com/InfiniTensor/InfiniTrain) `master` 分支（本 PR 基于提交 `9df8a0c` 派生）。复用框架现有 `Tensor`、`Autograd`、`Module`、`Optimizer`、`DataLoader`、`Dispatcher`、`Checkpoint`、`LRScheduler`、CPU/CUDA Backend 与 CMake 构建测试体系；视觉算子、模型、训练示例及 CPU/CUDA kernel 为本队新增。

## 2. 数据集与模型结构

- **CIFAR-10 数据集**：[CIFAR-10 官方说明](https://www.cs.toronto.edu/~kriz/cifar.html)（Krizhevsky, Nair, Hinton）。训练/测试集各 50,000 / 10,000 张 32×32 RGB 图像；按赛题要求做 padding 4 随机裁剪、水平翻转与 Normalize。
- **ResNet-18（CIFAR 版）**：He et al., [Deep Residual Learning for Image Recognition (arXiv:1512.03385)](https://arxiv.org/abs/1512.03385)；结构配置对照 [torchvision.models.resnet](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py)。CIFAR 版采用 3×3 stride=1 Stem、4 个 BasicBlock stage、projection shortcut、全局平均池化与 10 类分类头，参数量 11,173,962。
- **MobileNetV2（width_mult = 1.0）**：Sandler et al., [MobileNetV2: Inverted Residuals and Linear Bottlenecks (arXiv:1801.04381)](https://arxiv.org/abs/1801.04381)；结构配置对照 [torchvision.models.mobilenetv2](https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv2.py)。采用 InvertedResidual（1×1 Expand → 3×3 Depthwise → 1×1 Project），参数量 2,236,682。

## 3. 数值参照与接口语义

PyTorch 仅作为**独立进程的数值对齐与吞吐对照参照**，不参与 InfiniTrain 运行时计算（无运行时 fallback 到 PyTorch）：

- [torch.nn.Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)、[torch.nn.BatchNorm2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html)、[torch.optim.SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html)、[torch.nn.parallel.DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)

## 4. 底层基础库与工具

| 依赖 | 用途 | 说明 |
|------|------|------|
| Eigen（仓库内置 `third_party/eigen`） | CPU GEMM | 赛题允许使用已引入的 BLAS 类基础库 |
| cuBLAS / CUDA 12.8 | CUDA Conv2d GEMM | CUDA 主路径为 im2col + cuBLAS GEMM；其余算子为自写 CUDA kernel |
| NCCL | DDP 梯度 allReduce | 复用框架已有 DDP 通信能力 |
| GoogleTest / CTest | 单元测试 | 复用框架已有测试设施 |
| clang-format / Black | 代码格式化 | 遵循仓库既有配置 |
| pandoc | 中期技术文档转 DOCX | 仅用于报告排版 |

## 5. 辅助工具使用说明

开发过程中使用 AI 辅助工具进行代码整理、对齐脚本编写与技术文档润色；所有代码、测试结果与报告均经本队成员人工设计、审查与实跑验证，未提交未经审查的自动生成代码。
