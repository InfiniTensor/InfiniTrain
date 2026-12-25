# 视觉训练支持设计文档（ResNet-18 / MobileNetV2）

> 状态：设计草案，尚无实现代码。本文档说明设计边界、与现有框架的衔接点、已核实的现状差距与未覆盖范围，供 review 讨论。

## 1. 目标与范围

在 InfiniTrain 现有 Tensor、Autograd、Module、Optimizer、DataLoader 与 CPU / CUDA Backend 之上，补齐小型视觉模型训练所需的算子与框架能力，使 ResNet-18 与 MobileNetV2 能在 CIFAR-10 上完成端到端训练。

MVP 范围：

- `Conv2d`：支持 `stride`、`padding`、`bias`、`groups`（含 `groups = in_channels` 与 `groups = 1`），`dilation` 固定为 1。
- `BatchNorm2d`：training / evaluation 两种模式，`eps`、`momentum` 可配置，`running_mean` / `running_var` 作为 buffer 管理。
- `ReLU`、`ReLU6`、`MaxPool2d`、`AdaptiveAvgPool2d`（至少支持 `output_size = 1`）、`Flatten`、残差 `Add`。
- `Linear`、`CrossEntropyLoss` 复用现有实现。

不覆盖：View / Stride 机制；`Conv2d` 的全部参数组合；FP16 / BF16 混合精度（列为后续可扩展方向）。

## 2. 现状差距（已核实）

| 能力 | 现状 | 位置 |
|---|---|---|
| `Conv2d` / `BatchNorm2d` / `MaxPool2d` | 无任何实现，全仓检索仅 2 处命中且都在初始化枚举里 | `infini_train/include/nn/init.h:33`、`src/nn/init.cc:114` |
| 归一化 | 只有 `LayerNorm` 与 `RMSNorm` | `include/nn/modules/normalization.h:16,33` |
| `AdaptiveAvgPool2d` / `ReLU6` / `AvgPool` | 全仓 0 命中 | — |
| `Module::train()` / `eval()` | 不存在，无 `is_training` 标志 | `include/nn/module.h` |
| Optimizer 状态 | `Optimizer::StateDict()` 基类直接 `return {}`，`SGD` 未 override（`Adam` 有） | `src/optimizer.cc:44-47` |
| SGD 超参 | 无 `momentum`、无 `weight_decay` | `include/optimizer.h:70-79` |
| 初始化 | 无 `KaimingNormal`（torchvision 的 ResNet / MobileNetV2 均用 `kaiming_normal_`） | `include/nn/init.h` |
| CUDA 架构 | `set_target_properties` 硬编码 `"75;80;90"`，target 属性优先于缓存变量，`-D` 传参无效 | `CMakeLists.txt:118` |
| cuDNN | 全仓 0 命中，未链接 | — |
| 连续性 | `Tensor` 无 stride，`IsContiguous()` 恒 `true` | `src/tensor.cc:500` |
| Checkpoint | `TrainerState` 无 `epoch` 字段，RNG state 明确未实现 | `include/utils/checkpoint.h:16-17` |
| DDP | 目录完整（`distributed_data_parallel.h`、`param_and_grad_buffer.h`、`reducer.h`），但只对 buffer 做设备校验、无广播同步 | `include/nn/parallel/ddp/` |

## 3. 分层设计

沿用现有 `Linear` 的链路范式（kernel → autograd → module → test，一个 `Linear` 全链路约 794 行）：

1. **Kernel 层**：每个算子提供 CPU 与 CUDA 实现，前向与反向各一份。卷积反向按 `grad_input` / `grad_weight` / `grad_bias` 三个输出组织，`groups` 通过分组循环或分组 GEMM 处理。
2. **Autograd 层**：为每个算子注册前向节点与反向节点，反向节点按算子语义组合现有 `Gemm`、`Elementwise`、`Reduction` 等 kernel，不新增重复实现。
3. **Module 层**：`Conv2d`、`BatchNorm2d`、`MaxPool2d`、`AdaptiveAvgPool2d` 暴露与 PyTorch 一致的构造参数与 `forward` 语义，不暴露底层实现细节。

**布局收敛**：布局相关判断（非连续、dtype、设备）统一在框架层处理，算子内部不再各自判断。MVP 阶段非连续输入通过 `contiguous()` 物化后执行。

## 4. Module 模式切换

- `Module` 增加 `train()` / `eval()`，递归作用于子模块，并维护 `is_training` 标志。
- `Parameters()` 与 `Buffers()` 已有区分（`module.h:75,87`），BatchNorm 的 `running_mean` / `running_var` 走 buffer，保证不被 Optimizer 更新。
- `BatchNorm2d` 训练态使用当前 batch 统计量并更新 running statistics，推理态使用 running statistics；反向传播中 batch 统计量相关梯度需正确。

## 5. Optimizer 与 Checkpoint

- `SGD` 增加 `momentum` 与 `weight_decay`（基准配置要求 0.9 / 5e-4），并 override `StateDict()` 导出 momentum buffer 与 step 计数。
- `TrainerState` 增加 `epoch`；补齐 RNG 状态保存与恢复。
- Checkpoint 至少包含模型参数、Optimizer 状态、epoch / step、学习率调度器状态、BatchNorm running statistics 与 RNG 状态。
- 兼容性：新增 buffer 与 SGD 新增状态会让旧 checkpoint 在 `LoadStateDict` 时走到 `LOG(FATAL)`（`src/nn/module.cc:281-284`），需明确这是有意的破坏性变更还是需要兼容分支，待 review 确认。

## 6. DDP 适配

- 复用现有 DDP 的 param / grad buffer 与 reducer，ResNet-18 双卡训练作为验收目标。
- 各 rank 数据分片需不重叠且并集覆盖全量，通过打印样本索引校验。
- BatchNorm 的 running statistics 属于 buffer，现有实现只做设备校验、无广播同步。设计取向待定：保持各 rank 独立更新（与 PyTorch 默认 `SyncBatchNorm` 关闭时的行为一致），还是显式同步。需在实现前确认。

## 7. 网络结构

- ResNet-18（CIFAR 版）：Stem 卷积、4 个 stage 的 BasicBlock、projection shortcut、Global Average Pooling、10 类分类头。
- MobileNetV2：`Conv-BN-ReLU6`、`InvertedResidual`（Expand 1x1 → Depthwise 3x3 → Project 1x1）、stride 为 1 时的 residual connection、GAP 与分类头，`width_mult = 1.0`。
- 两类网络的结构配置抽取为单一来源（一份配置同时供 InfiniTrain 实现与 PyTorch 对标脚本读取），避免逐层比对时出现偏差。

## 8. 数据与训练示例

`example/cifar10/`：CIFAR-10 binary / Python version 读取、训练与测试划分、batch 加载、Normalize、随机裁剪（padding 4）与水平翻转、CPU / CUDA 设备切换、训练与评估流程、Checkpoint 保存与恢复。

训练日志输出 epoch、step、learning rate、train loss、test loss、test accuracy、吞吐量与峰值显存。

基准配置：`batch_size = 128`、`epoch = 20`、FP32、SGD（momentum 0.9、weight decay 5e-4）配 cosine 学习率（初始 lr 0.1）。

## 9. 与 PyTorch 的对齐方案

- 提供结构完全一致的 PyTorch 对标脚本，初始权重、输入数据、BatchNorm 状态与训练配置一致。
- 提供 PyTorch 权重导出脚本，转换为 InfiniTrain 已支持的二进制格式（`.safetensors` 或 `.bin`），存放于 `example/cifar10/weights/`。
- 对齐范围：forward logits、CrossEntropyLoss、Conv2d / BatchNorm / Linear 参数梯度、一次 Optimizer Step 后的参数、BatchNorm running statistics、多 step loss 趋势；覆盖 batch size 1 / 8 / 128、输入分辨率 32 / 64、stride 与 padding 组合、1x1 与 depthwise 卷积、两种 BatchNorm 模式、Checkpoint 加载、CPU 与 CUDA。
- 阈值按赛题给定的 6 行表逐项断言，并输出每项的实际数值（最大误差、均值、分位数）。

## 10. 构建与测试

- CUDA 架构：`CMakeLists.txt:118` 的硬编码需改为可通过 `CMAKE_CUDA_ARCHITECTURES` 配置，以覆盖 RTX 5090 的 `sm_120`（需 CUDA 12.8 及以上）。
- 单元测试需在 CPU-only 环境可跑通，CUDA 用例自动 skip。
- 现有基线（GPT-2 / LLaMA3 / MNIST 构建与测试）需保持通过，不破坏现有公共接口。

## 11. 未覆盖范围

- View / Stride 机制与非连续输入的零拷贝处理。
- `Conv2d` 的 `dilation > 1`、任意 `groups` 组合。
- FP16 / BF16 混合精度训练。
- MobileNetV2 的 DDP 训练。
- 算子级 profiling 与性能优化（im2col + GEMM 之外的 Winograd、隐式 GEMM 等）。
