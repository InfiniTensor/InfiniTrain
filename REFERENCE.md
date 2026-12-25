# REFERENCE.md

本文件列出“InfiniTrain 小型视觉模型训练支持”赛题当前提交（初版 PR，2026-12-25）所参考的外部资源。所有 C++/CUDA 实现均为本队（零队，成员 Luoxhei / GitHub ID: Gabriel-Xe）独立编写，未复制、粘贴任何外部开源项目的源代码片段；外部资源仅用于核对接口语义、算法公式、网络结构配置与数值定义。

## 1. InfiniTrain 上游仓库

- **参考资源名称**：InfiniTensor/InfiniTrain（本赛题目标仓库，基线 commit `9df8a0c`）
- **链接**：https://github.com/InfiniTensor/InfiniTrain
- **参考的具体内容**：项目结构与编码规范（`AGENTS.md`、`.clang-format`）；`nn::Module`、`nn::Linear`、`autograd::Function`、`Dispatcher`、CPU/CUDA kernel 注册、优化器、DataLoader、Checkpoint 与测试注册的既有组织方式，作为新增视觉算子与示例的接入模板；`example/mnist` 与 `example/gpt2` 作为设备切换与训练流程的参考。
- **修改与优化说明**：所有视觉算子、Autograd Function、CPU/CUDA kernel、Module 模式切换、网络结构、CIFAR-10 数据读取与训练示例均为独立新增；同时修复了上游 MNIST 示例的对象所有权与图像采样步长缺陷，以及 Windows/MinGW 下的少量可移植性问题（`std::numbers::pi`、`localtime_s`、`_putenv_s`、测试文件句柄关闭）。
- **开源协议**：Apache-2.0。
- **其他说明**：本 PR 为基于该仓库的修改，不涉及复制其他仓库代码。

## 2. PyTorch / torchvision 官方文档与参考实现

仅用于核对接口参数语义、数学公式与参考网络结构配置，未复制其中 Python 代码。

### 2.1 PyTorch `torch.nn` 算子语义

- **参考资源名称**：PyTorch 官方文档 `torch.nn.Conv2d`、`torch.nn.BatchNorm2d`、`torch.nn.MaxPool2d`、`torch.nn.AdaptiveAvgPool2d`、`torch.nn.ReLU`、`torch.nn.ReLU6`、`torch.nn.Flatten`、`torch.nn.CrossEntropyLoss`
- **链接**：
  - https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
  - https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html
  - https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html
  - https://docs.pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool2d.html
  - https://docs.pytorch.org/docs/stable/generated/torch.nn.ReLU.html
  - https://docs.pytorch.org/docs/stable/generated/torch.nn.ReLU6.html
  - https://docs.pytorch.org/docs/stable/generated/torch.nn.Flatten.html
  - https://docs.pytorch.org/docs/stable/nn.html
- **参考的具体内容**：`Conv2d` 的 `stride`/`padding`/`bias`/`groups` 参数与输出空间尺寸公式；`BatchNorm2d` 的训练/评估模式、`eps`/`momentum`/`affine` 语义及 running statistics 更新约定；`MaxPool2d` 窗口/步长/填充与最大值选择语义；`AdaptiveAvgPool2d(output_size=1)` 的全局平均语义；`ReLU`/`ReLU6` 端点与梯度定义；`Flatten` 的轴范围语义。
- **修改与优化说明**：上述语义由本队用 C++ 重新设计并实现为连续 FP32 NCHW 张量的 CPU 参考 kernel 与 CUDA 参考 kernel，接入 InfiniTrain 的 Module/Autograd/Dispatcher，MVP 范围内裁剪了未要求的参数组合（如 dilation>1、非连续输入物化等），并自行设计反向传播公式与测试。
- **开源协议**：PyTorch 为 BSD-3-Clause（文档版权归 PyTorch 基金会/贡献者所有，本 PR 未摘录文档原文）。

### 2.2 PyTorch BatchNorm 参考实现

- **参考资源名称**：PyTorch `torch/nn/modules/batchnorm.py`
- **链接**：https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/batchnorm.py
- **参考的具体内容**：参考其 `momentum`、`num_batches_tracked`、`running_mean`/`running_var` buffer 设计意图与语义约定（未查看或复制 C++/CUDA 内核实现）。
- **修改与优化说明**：在 InfiniTrain 中独立实现 `nn::BatchNorm2d`、Autograd 与 CPU/CUDA kernel，包括训练态有偏方差归一化、running_var 无偏更新、eval 模式使用 running statistics、反向保存本次前向统计等。
- **开源协议**：BSD-3-Clause。

### 2.3 torchvision `ResNet` / `MobileNetV2` 结构定义

- **参考资源名称**：torchvision `resnet.py`、`mobilenetv2.py`
- **链接**：
  - https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py
  - https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv2.py
- **参考的具体内容**：ResNet BasicBlock / projection shortcut / CIFAR stem 的结构配置思路；MobileNetV2 `InvertedResidual`（expand 1×1 → depthwise 3×3 → project 1×1）、`width_mult = 1.0`、stride=1 残差连接及 `Conv-BN-ReLU6` 的层配置。
- **修改与优化说明**：使用本队新增的 `nn::Conv2d`、`nn::BatchNorm2d`、`nn::ReLU6`、`nn::AdaptiveAvgPool2d` 等组件在 `example/cifar10/resnet.{h,cc}` 与 `mobilenet.{h,cc}` 中重新实现网络结构，并编写 CIFAR 版训练示例。
- **开源协议**：BSD-3-Clause。

## 3. 学术论文

### 3.1 Deep Residual Learning for Image Recognition（ResNet）

- **参考资源名称**：Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun, *Deep Residual Learning for Image Recognition*
- **链接**：https://arxiv.org/abs/1512.03385
- **参考的具体内容**：残差学习框架、BasicBlock（两个 3×3 卷积 + identity shortcut）以及维度变化时的 projection shortcut 设计。
- **修改与优化说明**：按 CIFAR-10 的 32×32 输入配置实现 4 个 stage（每 stage 2 个 BasicBlock，通道 64/128/256/512）与全局平均池化分类头，并接入本框架 Autograd 完成训练验证。
- **开源协议**：不适用（论文，仅参考公开算法与结构描述）。

### 3.2 MobileNetV2: Inverted Residuals and Linear Bottlenecks

- **参考资源名称**：Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, Liang-Chieh Chen, *MobileNetV2: Inverted Residuals and Linear Bottlenecks*
- **链接**：https://arxiv.org/abs/1801.04381
- **参考的具体内容**：倒残差结构（扩展 1×1 卷积 → 3×3 depthwise 卷积 → 线性 1×1 投影）、ReLU6 激活、width multiplier 配置与 stride=1 时残差连接。
- **修改与优化说明**：在 `example/cifar10/mobilenet.{h,cc}` 中独立实现 `width_mult=1.0` 的 CIFAR 版结构，并用分组卷积（depthwise）与 1×1 pointwise 卷积验证分组卷积能力。
- **开源协议**：不适用（论文，仅参考公开算法与结构描述）。

## 4. 工具使用与独立完成声明

- 开发过程采用策划、编码、独立验收的分角色协作流程；代码草稿、测试与文档在 AI 编程助手辅助下完成，并经负责人 Luoxhei 审核、在本地实际构建与运行测试后提交。所有设计选择、代码整理、验证证据与最终提交由本队负责。
- 除上述资源外，未参考其他外部开源项目的核心代码片段或实现思路；如后续阶段新增参考资源，将在最终 PR 中补充更新本文件。