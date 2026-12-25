# InfiniTrain 小型视觉模型训练支持（T2-2-2）设计说明

- 小组：`heyewuyue`
- 成员：张杰（GitHub：`heyew`）
- 目标仓库：`InfiniTensor/InfiniTrain`
- 分支：`2026-fall-heyew-T2-2-2`
- PR 标题：`[2026秋季][T2-2-2] heyew`

> 当前为初版设计文档，实际文件路径和接口以合入时的代码实现为准。

## 1. 目标

在 `InfiniTrain` 现有框架上补齐 CPU / CUDA 视觉算子、模块状态管理和 CIFAR-10 训练入口，跑通 ResNet-18（CIFAR 版）和 MobileNetV2（`width_mult=1.0`），并完成：

- 完整 checkpoint 保存与续训
- ResNet-18 双卡 DDP
- 与 PyTorch 同权重/同输入的数值对齐
- 既有 GPT-2 / LLaMA3 / MNIST 回归和性能记录

## 2. 模块改动范围

1. **算子与 Autograd（CPU + CUDA 前后向）**
   - `Conv2d`：`stride`、`padding`、`bias`、`groups`（`dilation=1`），覆盖标准卷积、1×1 pointwise 和 `groups == in_channels` 的 depthwise。输入约定 NCHW 连续内存，框架层必要时先 `contiguous()`。
   - `BatchNorm2d`：区分 `train`（计算 batch 统计量并更新 running stats）和 `eval`（使用 running stats）。
   - `MaxPool2d`：保存 argmax 索引用于反向。
   - `AdaptiveAvgPool2d`：至少支持全局平均池化 `1×1`。
   - `ReLU` / `ReLU6`、`Flatten`、残差 `Add`。
2. **框架层**
   - `nn::Module` 增加递归 `train()/eval()`。
   - 区分可训 `parameter` 和非可训 `buffer`（BN 的 `running_mean`、`running_var` 等），buffer 不进优化器但随序列化与设备迁移处理。
3. **训练示例（`example/cifar10/`）**
   - CIFAR-10 数据读取、随机裁剪和水平翻转增强、评估与日志。
   - ResNet-18（CIFAR 版 stem 用 3×3 stride=1、无 maxpool）与 MobileNetV2（`width_mult=1.0`）。
   - Checkpoint 字段：参数、BN buffers、优化器状态、scheduler、epoch/step、RNG 状态。
4. **双卡 DDP（ResNet-18）**
   - 单机双进程 + NCCL，样本分片全覆盖且无重叠，BN buffer 同步。
   - 尾 batch 如果不能被卡数整除，按各 rank 实际样本数加权；若开启梯度累积，末尾不完整 step 按实际 micro-batch 数求均值。

## 3. 验证清单

- PyTorch 对照：batch `1/8/128`、分辨率 `32/64`、stride/padding、1×1 和 depthwise、`train`/`eval`、一步更新、BN 状态、多步 loss、checkpoint 加载。
- CIFAR-10 FP32 / batch 128 / 20 epoch 测试集精度门槛：有增强 ResNet-18 ≥ 80%、MobileNetV2 ≥ 70%；无增强 ≥ 75% / 65%。
- 双卡 DDP allreduce 后梯度与单卡逐元素误差 ≤ `1e-5`。
- 既有 GPT-2 / LLaMA3 / MNIST 回归、CPU-only 构建、CI（`clang-format` / `black` / `IWYU` / `clang-tidy`）。
