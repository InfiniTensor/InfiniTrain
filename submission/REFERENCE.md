# 参考资料与辅助记录（REFERENCE.md）

本文件是 `HONOR_CODE.md` 第二节「参考资源说明」提及的 `REFERENCE.md`，随 PR 一并提交。按官方《诚信守则（Honor Code）》模板第二节的情况 2（有参考外部开源代码及相关资源）逐项列出参考资源，并记录人工参与和辅助工具情况。许可证按各资源的原始仓库 LICENSE 或页面核对。

## 一、参考资源

### 1. InfiniTrain 原始代码（基线）

1. 参考开源项目/资源名称：InfiniTrain（InfiniTensor/InfiniTrain），基线提交 `bf8d20836ba800084e78caface3022bcb282f964`；本 PR 的基底为 `master@9df8a0ce764ca5976d24911c77b763a3a8004c87`。
2. 参考资源链接：https://github.com/InfiniTensor/InfiniTrain/tree/bf8d20836ba800084e78caface3022bcb282f964
3. 参考的具体内容：基线仓库的框架代码、接口与构建/测试配置，是本项目开发与接口约定的起点——`infini_train/include/nn/modules/module.h`（Module / CloneableModule / Parameter）、`infini_train/include/tensor.h`、`infini_train/include/autograd/`（计算图与算子反向注册）、`infini_train/include/optimizer.h`（SGD）、`infini_train/src/core/runtime/`（设备与流）、`infini_train/src/kernels/{cpu,cuda}/`（kernel 注册方式）、`CMakePresets.json`、`tests/` 与 `example/` 的组织方式。
4. 本人对参考内容的修改与优化说明：在该基线上完成本 PR 的 69 个路径改动——新增 Conv2d（整型 stride/padding/bias/groups，含 depthwise 与 1×1）、BatchNorm2d、MaxPool2d、AdaptiveAvgPool2d、ReLU / ReLU6 的 CPU 与 CUDA 前向、反向和 autograd；扩展 Module 的 `train()` / `eval()` 递归切换与 buffer 保存；新增 CIFAR-10 数据集读取（`example/cifar10/dataset.{h,cc}`）、ResNet-18 与 MobileNetV2 训练示例（`example/cifar10/models.{h,cc}`、`main.cc`、`training_checkpoint.{h,cc}`）、视觉单测与验收脚本（`tests/vision/*`）；CUDA 卷积前向按图像执行批量 GEMM。全部改动即本 PR 相对基线 `9df8a0c` 的 Files changed（69 个路径）。
5. 开源协议：MIT（仓库根目录 `LICENSE`），提交保留原版权与许可证信息。
6. 其他需要补充说明的信息：上游 `bf8d208` 与 `9df8a0c` 之间只有 `scripts/run_models_and_profile.bash` 的两次提交差异，候选继承当前 `master` 的脚本。

### 2. torchvision 0.21.0 ResNet 实现

1. 参考开源项目/资源名称：torchvision 0.21.0 `torchvision/models/resnet.py`
2. 参考资源链接：https://github.com/pytorch/vision/blob/v0.21.0/torchvision/models/resnet.py
3. 参考的具体内容：`BasicBlock`（该文件第 59–105 行：`conv1` / `bn1` / `relu` / `conv2` / `bn2` 与 `downsample`）的残差块结构与参数命名，`ResNet.__init__`（第 166 行起）与 `_make_layer`（第 225 行起）的 stage 结构 `[2,2,2,2]` 及 10 类分类头。对应本 PR 的 `example/cifar10/models.cc` 的 `BasicBlock`（第 78–108 行）、`ResNetStage`（第 110–117 行）、`ResNet18`（第 119–145 行），以及 `example/cifar10/reference_models.py` 的 PyTorch 对照 `make_model`（第 37–59 行）。
4. 本人对参考内容的修改与优化说明：未复制 torchvision 源码；用 InfiniTrain 的 Module 与新增的 Conv2d / BatchNorm2d / ReLU / AdaptiveAvgPool2d / Linear 重写前向，并实现反向与参数布局。按 CIFAR-10 要求把 stem 改为 3×3、stride 1 卷积并省略 stem max pool（`reference_models.py` 第 43–48 行；`models.cc` 第 122 行 `Conv(3, 64, 3, 1, 1)`）。PyTorch 侧只调用 `torchvision.models.resnet18` 构造对照模型，权重通过 state_dict 交换。
5. 开源协议：BSD-3-Clause（torchvision 仓库 LICENSE）。
6. 其他需要补充说明的信息：参数命名与 state_dict 键对齐 torchvision，用于与 PyTorch 参考逐张量比较。

### 3. torchvision 0.21.0 MobileNetV2 实现

1. 参考开源项目/资源名称：torchvision 0.21.0 `torchvision/models/mobilenetv2.py`
2. 参考资源链接：https://github.com/pytorch/vision/blob/v0.21.0/torchvision/models/mobilenetv2.py
3. 参考的具体内容：`InvertedResidual`（第 19–65 行）的 expand → depthwise 3×3 → project 结构与 ReLU6；`MobileNetV2.__init__`（第 67 行 `class MobileNetV2` 及第 68 行起）的 stage 表、通道与 `width_mult`；工厂函数 `mobilenet_v2`（第 228 行起）。对应本 PR 的 `example/cifar10/models.cc` 的 `InvertedResidual`（第 147–175 行）、`MobileNetV2`（第 184–224 行）与 `example/cifar10/reference_models.py`。
4. 本人对参考内容的修改与优化说明：`width_mult = 1.0`；stem 的 3×3 卷积 stride 改为 1（`models.cc` 第 187、198 行 `ConvNormRelu6(3, 32, 3, 1)`；`reference_models.py` 第 50–57 行）；两端分类头省略 Dropout（InfiniTrain 没有对应的 Dropout 层），保留 torchvision 的 `classifier.1` 10 类 Linear 键；C++ 侧重写前向、反向与 autograd。
5. 开源协议：BSD-3-Clause（torchvision 仓库 LICENSE）。
6. 其他需要补充说明的信息：同第 2 项，参数命名与 state_dict 键对齐 torchvision。

### 4. PyTorch BatchNorm 源码

1. 参考开源项目/资源名称：PyTorch `torch/nn/modules/batchnorm.py`（分支 `main`）
2. 参考资源链接：https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/batchnorm.py
3. 参考的具体内容：`BatchNorm2d` / `_BatchNorm` 的训练态与评估态前向语义，`running_mean`、`running_var`、`num_batches_tracked` 缓冲的更新与保存方式，以及 `eps`、`momentum` 的含义；用于 `infini_train/include/nn/modules/batch_norm2d.h`、`infini_train/src/nn/modules/batch_norm2d.cc` 与 `infini_train/src/kernels/{cpu,cuda}/batch_norm2d.*` 的语义对齐。
4. 本人对参考内容的修改与优化说明：按 InfiniTrain 的 Tensor / Module 机制重新实现训练态（按每通道 N×H×W 求均值与有偏方差、running_var 用无偏校正更新）与评估态前向、反向公式；`num_batches_tracked` 以 int64 标量保存；`train()` / `eval()` 递归切换。
5. 开源协议：BSD-3-Clause 风格三条款许可（PyTorch 仓库 LICENSE）。
6. 其他需要补充说明的信息：仅作语义核对，未复制源码。

### 5. CIFAR-10 数据集和数据报告

1. 参考开源项目/资源名称：CIFAR-10 数据集（Alex Krizhevsky）
2. 参考资源链接：https://www.cs.toronto.edu/~kriz/cifar.html
3. 参考的具体内容：数据集划分（训练 50,000 张、测试 10,000 张）与 binary 批次文件格式，用于 `example/cifar10/dataset.{h,cc}` 的读取；基准增强（零填充 4 随机裁剪、随机水平翻转、按通道归一化）按题面配置实现。
4. 本人对参考内容的修改与优化说明：数据文件不随本 PR 提交，由使用者通过环境变量提供；读取与增强为本项目自行实现。
5. 开源协议：该页面未标注开源许可证；本 PR 不包含数据集文件。
6. 其他需要补充说明的信息：官方归档 MD5 为 `c32a1d4ab5d03f1284b67883e8d87530`。

### 6. 论文

1. 参考开源项目/资源名称：Deep Residual Learning for Image Recognition（ResNet）；MobileNetV2: Inverted Residuals and Linear Bottlenecks
2. 参考资源链接：https://arxiv.org/abs/1512.03385 ； https://arxiv.org/abs/1801.04381
3. 参考的具体内容：网络结构命名与通道/重复次数配置（ResNet-18 的 `[2,2,2,2]` 与 MobileNetV2 的 stage 表）。两条论文链接由官方题面列出。
4. 本人对参考内容的修改与优化说明：不适用；未复制论文文本、图或表格。
5. 开源协议：不适用（论文）。
6. 其他需要补充说明的信息：若在最终报告中使用论文的具体主张，须逐项核对原文。

### 7. 官方赛题与指南

1. 参考开源项目/资源名称：2026 秋季启元人工智能大赛 训练系统赛道赛题「InfiniTrain 视觉模型训练支持」与《大赛指南》（飞书文档）
2. 参考资源链接：https://gxtctab8no8.feishu.cn/wiki/KKkFw60JfiP9NokIuiScjxaFnsd ； https://gxtctab8no8.feishu.cn/docx/GPqidVVauoCijCxqYyLcOYGqnrh
3. 参考的具体内容：题面第六节的 11 项技术验收与 4 项提交要求、数值阈值、精度门槛、RTX 5090 与双卡 DDP 要求、分支与 PR 命名规范。2026 年 12 月 1 日复核（页面显示 2026 年 12 月 1 日修改，该版新增入围规则）。快照见 `evidence/review/sources/official-review-20261202.json`。
4. 本人对参考内容的修改与优化说明：不适用（官方文档）。
5. 开源协议：不适用。
6. 其他需要补充说明的信息：报告与验收表按该版本逐条引用。

## 二、辅助工具与人工参与

- 本次开发、代码修改、调试、材料整理使用了 Hermes Agent 及其配置的模型辅助。测试与性能数值来自报告所列的实际程序输出；尚未运行的项目在报告中标记为缺失。
- 人工参与设计、审阅、采纳或修改的具体情况：文一凡确定赛题方向与验收目标，设定算力与提交边界，审阅关键结果与提交材料，确认最终提交范围。
- 若后续使用其他资料、模型、工具或协作者成果，由实际使用者在此追加用途与可核验来源。实际署名和诚信确认由参赛者本人完成。

## 三、实测数据来源

单张 RTX 5090 使用全局 batch 128 和基准增强训练 CIFAR-10。第 20 轮独立加载 checkpoint 后，ResNet-18 正确分类 9,222/10,000 张（92.22%），MobileNetV2 为 8,815/10,000 张（88.15%），均超过各自的 80% 和 70% 门槛。

ResNet-18 卷积前向按图像执行批量 GEMM，单、双卡保持相同的每图矩阵形状。冻结 BN、全局 batch 8 时，两 rank 各 62 项梯度全部通过，124/124 项的最大绝对误差为 5.96046e-8（阈值 1e-5）。全局 batch 128 时，单卡和双卡分别为 3,413.76 和 5,319.22 图/秒，加速 1.55817 倍。

CPU 与 CUDA 普通 FP32 对照各有 2 组 eval 通过、4 组 train 超差。两模型在 batch 1、64×64 的评估达标，在 batch 8 和 128、32×32 的训练对照超差。

证据入口（相对本 PR 提交包）：工作区 `../runs/moark-dual5090/conv-batch/verified.json`；审阅 ZIP `review/conv-batch-review/runs/conv-batch/verified.json`。逐轮记录、末轮复评、双卡梯度、性能和回归分别见 training、ddp、benchmark 和 regression，普通对照见 parity。

历史 67 路径版的 ResNet-18 准确率为 92.53%，双卡加速为 1.586808 倍。仅修复 INT64 标签切片的历史版仍有 112/124 项梯度超差。

12 月 7 日复核题面。数值对齐小节要求 CPU 和 CUDA 同时达到各自判据，并注明该小节只约束数值对齐。第六节另要求两模型在两设备上的第 20 轮测试精度。两模型均已取得 CPU 和 CUDA 的末轮独立复评。ResNet-18 的 CPU 备用机使用 PyTorch 2.6.0+cpu 和 torchvision 0.21.0+cpu，按 CIFAR-10 原始标签核对 10,000 条逐图预测。[题面和指南快照](evidence/review/sources/official-review-20261202.json) · [CPU ResNet-18 末轮复评](evidence/runs/cpu-continued-20/resnet18-checkpoint-eval/epoch20-research-recheck/README.md) · [CPU MobileNetV2 末轮复评](evidence/runs/cpu-continued-20/independent-step7820/receipt.json)

按送审 ZIP 包根定位：候选补丁为 `fixed-candidate/candidate.patch`，训练命令见 `example/cifar10/README.md`。在 `review/conv-batch-review/runs/conv-batch/` 下，`ddp-recomputed.json` 保存梯度复算，`cpu-control/` 保存普通与共用掩码对照，`cpu-residual/` 保存四项 scale 的结果和运行回执，`stem/`、`diagnostics/` 保存 CUDA 诊断，`quality/` 保存隔离补丁与检查结果。工作区私有原件以 `evidence/runs/moark-dual5090/conv-batch/` 为根。
